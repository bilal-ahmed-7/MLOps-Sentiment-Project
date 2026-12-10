"""Validate Kubernetes deployment/service manifests and least-privilege AWS IAM template."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def test_k8s_deployment_defines_replicas_probes_limits_and_non_root_security():
    dep = _load("k8s/api-deployment.yaml")
    assert dep["kind"] == "Deployment"
    assert dep["spec"]["replicas"] >= 2
    assert dep["spec"]["selector"]["matchLabels"] == dep["spec"]["template"]["metadata"]["labels"]

    pod_spec = dep["spec"]["template"]["spec"]
    container = pod_spec["containers"][0]
    assert container["ports"][0]["containerPort"] == 8000
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert {"requests", "limits"} <= set(container["resources"])

    sec = container["securityContext"]
    assert sec["runAsNonRoot"] is True
    assert sec["allowPrivilegeEscalation"] is False
    assert sec["readOnlyRootFilesystem"] is True
    assert "ALL" in sec["capabilities"]["drop"]
    assert any(m["mountPath"] == "/tmp" for m in container["volumeMounts"])
    assert any(v["name"] == "tmp-dir" for v in pod_spec["volumes"])


def test_k8s_service_matches_deployment_selector():
    dep = _load("k8s/api-deployment.yaml")
    svc = _load("k8s/api-service.yaml")
    assert svc["kind"] == "Service"
    assert svc["spec"]["selector"] == dep["spec"]["template"]["metadata"]["labels"]
    port = svc["spec"]["ports"][0]
    assert port["port"] == 80 and port["targetPort"] == "http"


WILDCARD_ACTIONS = {"ecr:GetAuthorizationToken", "ecs:DescribeTaskDefinition", "ecs:RegisterTaskDefinition"}


def _statements(cfn: dict) -> list[dict]:
    return cfn["Resources"]["DeploymentPolicy"]["Properties"]["PolicyDocument"]["Statement"]


def _actions(statement: dict) -> list[str]:
    return statement["Action"] if isinstance(statement["Action"], list) else [statement["Action"]]


def test_aws_iam_template_trusts_only_the_production_environment():
    cfn = _load("infra/ecs-eks-deployment-iam.yaml")
    trust = cfn["Resources"]["DeploymentRole"]["Properties"]["AssumeRolePolicyDocument"]["Statement"][0]
    condition = trust["Condition"]
    assert "StringLike" not in condition, "a wildcard subject would trust every branch and pull request"
    assert condition["StringEquals"]["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
    subject = condition["StringEquals"]["token.actions.githubusercontent.com:sub"]["Fn::Sub"]
    assert subject == "repo:${GitHubRepo}:environment:${GitHubEnvironment}"
    assert cfn["Parameters"]["GitHubEnvironment"]["Default"] == "production"


def test_aws_iam_template_grants_what_the_ecs_and_eks_deploy_steps_need_and_nothing_else():
    statements = _statements(_load("infra/ecs-eks-deployment-iam.yaml"))
    by_action = {action: stmt for stmt in statements for action in _actions(stmt)}

    # ECS has no resource-level permissions for these actions, and nothing else may use "*" except ECR login.
    assert by_action["ecs:RegisterTaskDefinition"]["Resource"] == "*"
    assert by_action["ecs:DescribeTaskDefinition"]["Resource"] == "*"
    for stmt in statements:
        if stmt["Resource"] == "*":
            assert set(_actions(stmt)) <= WILDCARD_ACTIONS

    # Registering the task definition passes both of its roles, and only to ECS tasks.
    pass_role = by_action["iam:PassRole"]
    assert len(pass_role["Resource"]) == 2
    assert any("${TaskExecutionRoleName}" in r["Fn::Sub"] for r in pass_role["Resource"])
    assert any("${TaskRoleName}" in r["Fn::Sub"] for r in pass_role["Resource"])
    assert pass_role["Condition"]["StringEquals"]["iam:PassedToService"] == "ecs-tasks.amazonaws.com"

    assert "eks:DescribeCluster" in by_action  # `aws eks update-kubeconfig`
    # The deployer neither reads model files from S3 nor writes logs; the image carries the model.
    assert not any(a.startswith(("s3:", "logs:")) for stmt in statements for a in _actions(stmt))


def test_deployed_task_definition_roles_match_the_roles_the_template_can_pass():
    template = _load("infra/ecs-eks-deployment-iam.yaml")["Parameters"]
    task_definition = (ROOT / "infra/ecs-task-definition.json").read_text(encoding="utf-8")
    assert f"role/{template['TaskRoleName']['Default']}\"" in task_definition
    assert f"role/{template['TaskExecutionRoleName']['Default']}\"" in task_definition


def test_deploy_workflow_uses_oidc_and_ecs_task_definition():
    deploy = _load(".github/workflows/deploy.yml")
    assert deploy["jobs"]["deploy-aws"]["permissions"]["id-token"] == "write"
    steps = deploy["jobs"]["deploy-aws"]["steps"]
    uses = [step.get("uses", "") for step in steps]
    assert any("aws-actions/configure-aws-credentials" in u for u in uses)
    assert any("aws-actions/amazon-ecr-login" in u for u in uses)
    assert any("aws-actions/amazon-ecs-deploy-task-definition" in u for u in uses)
    assert (ROOT / "infra/ecs-task-definition.json").exists()


def test_deploy_workflow_grants_the_oidc_token_only_to_the_deploy_job_and_only_runs_from_main():
    deploy = _load(".github/workflows/deploy.yml")
    assert "id-token" not in deploy["permissions"]
    assert "id-token" not in deploy["jobs"]["verify-before-deploy"].get("permissions", {})
    assert deploy["jobs"]["verify-before-deploy"]["if"] == "github.ref == 'refs/heads/main'"
    assert deploy["jobs"]["deploy-aws"]["needs"] == "verify-before-deploy"  # skipped together with it


UNTRUSTED_EXPRESSIONS = ("inputs.", "github.event", "github.head_ref", "steps.")


def test_no_workflow_interpolates_untrusted_expressions_into_shell_scripts():
    """`${{ ... }}` is pasted into the script text before the shell runs, so a crafted input becomes code."""
    offenders = []
    for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for job_name, job in _load(f".github/workflows/{workflow.name}")["jobs"].items():
            for step in job.get("steps", []):
                script = step.get("run", "")
                for expression in re.findall(r"\$\{\{(.*?)\}\}", script):
                    if any(marker in expression for marker in UNTRUSTED_EXPRESSIONS):
                        offenders.append(f"{workflow.name}:{job_name}:{step.get('name')}: {expression.strip()}")
    assert not offenders, "pass these through env: instead\n" + "\n".join(offenders)


def test_deploy_workflow_validates_image_tag_and_rollback_input_before_using_them():
    steps = _load(".github/workflows/deploy.yml")["jobs"]["deploy-aws"]["steps"]
    names = [step.get("name") for step in steps]
    assert names.index("Validate workflow inputs") < names.index("Authenticate to AWS via OIDC")
    script = next(step for step in steps if step.get("name") == "Validate workflow inputs")["run"]
    assert "IMAGE_TAG" in script and "ROLLBACK_TASK_DEFINITION" in script


def test_ec2_deployment_uses_ssm_and_pins_cloudwatch_permissions():
    deploy = _load(".github/workflows/deploy.yml")
    workflow_on = deploy.get("on", deploy.get(True))
    choices = workflow_on["workflow_dispatch"]["inputs"]["deploy_target"]["options"]
    assert "ec2-ssm" in choices
    steps = deploy["jobs"]["deploy-aws"]["steps"]
    assert any(step.get("name") == "Deploy approved GHCR image to EC2 through SSM" for step in steps)

    template = _load("infra/ec2-deployment-iam.yaml")
    trust = template["Resources"]["GitHubEc2DeploymentRole"]["Properties"][
        "AssumeRolePolicyDocument"
    ]["Statement"][0]["Condition"]["StringEquals"]
    assert trust["token.actions.githubusercontent.com:aud"] == "sts.amazonaws.com"
    assert trust["token.actions.githubusercontent.com:sub"] == {"Ref": "GitHubOIDCSubject"}
    assert "@208356489/" in template["Parameters"]["GitHubOIDCSubject"]["Default"]
    assert "@1458503523:environment:production" in template["Parameters"]["GitHubOIDCSubject"]["Default"]

    policies = template["Resources"]["GitHubEc2DeploymentRole"]["Properties"]["Policies"][0][
        "PolicyDocument"
    ]["Statement"]
    assert any("ssm:SendCommand" in statement["Action"] for statement in policies)
    instance_role = template["Resources"]["Ec2ApiInstanceRole"]["Properties"]
    managed_policy = instance_role["ManagedPolicyArns"][0]["Fn::Sub"]
    assert "AmazonSSMManagedInstanceCore" in managed_policy
    cw_policy = instance_role["Policies"][0]["PolicyDocument"]["Statement"]
    put_metrics = next(statement for statement in cw_policy if "cloudwatch:PutMetricData" in statement["Action"])
    assert put_metrics["Condition"]["StringEquals"]["cloudwatch:namespace"] == "MLOps/SentimentAPI"


def test_ec2_deployment_script_keeps_rollback_container_and_health_checks():
    script = (ROOT / "scripts/deploy_ec2.sh").read_text(encoding="utf-8")
    assert "docker pull" in script
    assert "docker rename sentiment-api \"$BACKUP\"" in script
    assert "docker start sentiment-api" in script
    assert "http://127.0.0.1:8000/health" in script
    assert "EXPECTED_RUN_ID" in script
    assert "source_run_id" in script

    config = _load("monitoring/cloudwatch/amazon-cloudwatch-agent.json")
    assert config["metrics"]["namespace"] == "MLOps/SentimentAPI"
    assert config["logs"]["logs_collected"]["files"]["collect_list"][0]["log_group_name"] == (
        "/mlops/sentiment/ec2/api"
    )


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_ec2_deployment_prunes_old_backup_containers_but_keeps_the_two_newest(tmp_path):
    """Run the real script against a fake `docker` and `curl` and see which containers it removes."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.log"
    backups = "\n".join(f"sentiment-api-previous-2026010{n}T000000Z" for n in (1, 2, 3, 4))
    (bin_dir / "docker").write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$@" >> "{log}"\n'
        f'if [ "$1" = ps ]; then printf \'%s\\n\' "{backups}"; fi\n',
        encoding="utf-8",
    )
    run_id = "a" * 32
    (bin_dir / "curl").write_text(
        "#!/usr/bin/env bash\n"
        f'case "$*" in *model-info*) echo \'{{"metadata": {{"source_run_id": "{run_id}"}}}}\';; esac\n',
        encoding="utf-8",
    )
    for tool in ("docker", "curl"):
        (bin_dir / tool).chmod(0o755)

    result = subprocess.run(
        ["bash", str(ROOT / "scripts/deploy_ec2.sh"), "ghcr.io/bilal-ahmed-7/mlops-sentiment-api:v1", run_id],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=60,
    )

    assert result.returncode == 0, result.stderr
    calls = log.read_text(encoding="utf-8").splitlines()
    removed = [name for call in calls if call.startswith("rm -f ") for name in call.split()[2:]]
    assert sorted(removed) == [
        "sentiment-api-previous-20260101T000000Z", "sentiment-api-previous-20260102T000000Z",
    ]
