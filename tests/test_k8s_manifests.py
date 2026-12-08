"""Validate Kubernetes deployment/service manifests and least-privilege AWS IAM template."""
from pathlib import Path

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


def test_aws_iam_template_enforces_oidc_repo_condition_and_scoped_resources():
    cfn = _load("k8s/aws-iam-role-policy.yaml")
    role = cfn["Resources"]["DeploymentRole"]["Properties"]
    condition = role["AssumeRolePolicyDocument"]["Statement"][0]["Condition"]
    assert "StringLike" in condition
    assert "token.actions.githubusercontent.com:sub" in condition["StringLike"]

    statements = cfn["Resources"]["DeploymentPolicy"]["Properties"]["PolicyDocument"]["Statement"]
    for stmt in statements:
        actions = stmt["Action"] if isinstance(stmt["Action"], list) else [stmt["Action"]]
        if stmt["Resource"] == "*":
            assert actions == ["ecr:GetAuthorizationToken"]


def test_deploy_workflow_uses_oidc_and_ecs_task_definition():
    deploy = _load(".github/workflows/deploy.yml")
    assert deploy["permissions"]["id-token"] == "write"
    steps = deploy["jobs"]["deploy-aws"]["steps"]
    uses = [step.get("uses", "") for step in steps]
    assert any("aws-actions/configure-aws-credentials" in u for u in uses)
    assert any("aws-actions/amazon-ecr-login" in u for u in uses)
    assert any("aws-actions/amazon-ecs-deploy-task-definition" in u for u in uses)
    assert (ROOT / "infra/ecs-task-definition.json").exists()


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
