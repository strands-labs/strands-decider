# Terraform

Deploy Strands Decider with Terraform if you'd rather not run CDK, or you
need the same recipe across different cloud providers or on-prem. There is
no SDK module yet — this page shows the shape so you can wire your own.

Decider serves plain HTTP (`strands-decider serve`), so the Terraform shape
is the usual one: build a container image, push it to a registry, and point
your compute at it.

- **When to pick it:** you already use Terraform for your stack; you want
  the same deploy against more than one cloud provider; you need to layer
  Decider into existing VPCs, IAM, or networking you control with Terraform.

## Container image

Decider is a pip install plus `strands-decider serve`; package that into a
container and push it to your cloud provider's container registry:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir strands-decider
EXPOSE 8000
CMD ["strands-decider", "serve", \
     "StrandsAgents/strands-decider-E2B-gemma4-v1-2610", \
     "--host", "0.0.0.0", "--port", "8000"]
```

`serve` listens on `127.0.0.1` unless you pass `--host`, and a load balancer
or another container cannot reach that address.

Build `--platform linux/amd64` for most cloud hosts; use a GPU-capable base
and host for the Gemma 4 12B / 26B-A4B models
([designs/inference](../../designs/inference.md#environments-for-serving)).

## AWS ECS / Fargate

The most portable Terraform target: ECS with a Fargate task running the
container, fronted by a public ALB.

```hcl
terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  type = string
}

variable "decider_image" {
  type = string
}

variable "vpc_id" {
  type = string
}

variable "subnet_ids" {
  type = list(string)
}

resource "aws_ecs_cluster" "decider" {
  name = "strands-decider"
}

resource "aws_cloudwatch_log_group" "decider" {
  name              = "/ecs/strands-decider"
  retention_in_days = 7
}

resource "aws_iam_role" "ecs_execution" {
  name_prefix = "strands-decider-exec-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_execution" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_security_group" "alb" {
  name_prefix = "strands-decider-alb-"
  vpc_id      = var.vpc_id

  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "decider" {
  name_prefix = "strands-decider-task-"
  vpc_id      = var.vpc_id

  ingress {
    from_port       = 8000
    to_port         = 8000
    protocol        = "tcp"
    security_groups = [aws_security_group.alb.id]
  }

  # The task downloads the model from Hugging Face when it starts.
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_lb" "decider" {
  name               = "strands-decider"
  load_balancer_type = "application"
  subnets            = var.subnet_ids
  security_groups    = [aws_security_group.alb.id]
}

resource "aws_lb_target_group" "decider" {
  name        = "strands-decider"
  port        = 8000
  protocol    = "HTTP"
  target_type = "ip"
  vpc_id      = var.vpc_id

  health_check {
    path = "/ping"
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.decider.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.decider.arn
  }
}

resource "aws_ecs_task_definition" "decider" {
  family                   = "strands-decider"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = "8192"
  memory                   = "32768"
  execution_role_arn       = aws_iam_role.ecs_execution.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  ephemeral_storage {
    size_in_gib = 50
  }

  container_definitions = jsonencode([{
    name         = "decider"
    image        = var.decider_image
    portMappings = [{ containerPort = 8000, hostPort = 8000 }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.decider.name
        awslogs-region        = var.aws_region
        awslogs-stream-prefix = "decider"
      }
    }
  }])
}

resource "aws_ecs_service" "decider" {
  name                              = "strands-decider"
  cluster                           = aws_ecs_cluster.decider.id
  task_definition                   = aws_ecs_task_definition.decider.arn
  launch_type                       = "FARGATE"
  desired_count                     = 1
  health_check_grace_period_seconds = 900

  network_configuration {
    subnets          = var.subnet_ids
    security_groups  = [aws_security_group.decider.id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.decider.arn
    container_name   = "decider"
    container_port   = 8000
  }

  depends_on = [aws_lb_listener.http]
}

output "url" {
  value = "http://${aws_lb.decider.dns_name}"
}
```

`terraform output url` prints the ALB address. Hit `POST /v1/systemone` on
it once the target is healthy, with the same request shape as
[Local](local.md). The listener is plain HTTP on port 80 and open to the
internet; add an HTTPS listener with your certificate, or front the service
with API Gateway + a VPC Link if you want IAM-authenticated requests.

### Sizing

The E2B v1 model runs in float32 on CPU, about 19 GB of weights
([deploy/sagemaker](../../deploy/sagemaker/README.md#choosing-a-model)). On
one 8 vCPU / 32 GB task in us-east-1, with this page's image
(`strands-decider` 0.4.0 from PyPI):

- Memory peaked at about 20.3 GB, and the task's storage at about 20 GB
  (the image plus the model download). A 2 vCPU / 8 GB task is killed with
  `OutOfMemoryError` while it loads the weights, and Fargate's default 20 GiB
  of ephemeral storage leaves little headroom, hence `ephemeral_storage`.
- From task start to a healthy target took about 10 minutes, 430 s of it
  the server's warm-up. `health_check_grace_period_seconds` keeps ECS from
  replacing the task in that time.
- One request with three questions took about 3.5 s end to end through the
  ALB; four at a time took about 14.5 s each.

Other models need other sizes: see the table in
[deploy/sagemaker](../../deploy/sagemaker/README.md#choosing-a-model).
Fargate tasks have no GPU.

### Variables

| Variable | Purpose |
| --- | --- |
| `decider_image` | The image URI in ECR (or a public registry) |
| `aws_region` | The region to deploy into |
| `vpc_id` | The VPC for the ALB, the task, and their security groups |
| `subnet_ids` | Public subnets in that VPC, in at least two AZs (the ALB needs two) |

## Other targets

Same pattern, different resources — pick the module that matches your
cloud provider:

- **Serverless container service** — a single resource per provider
  (`google_cloud_run_v2_service`, `azurerm_container_app`, etc.); set a
  minimum instance count to keep a warm replica, or let it scale to zero
  for bursty traffic.
- **Managed Kubernetes** — `kubernetes_deployment` + `kubernetes_service`
  with a GPU node pool for the larger models.
- **Bare metal** — any Linux VM; a `null_resource` with a `remote-exec`
  provisioner to run `strands-decider serve` under systemd works.

## Deploy

```bash
terraform init
terraform plan
terraform apply
```

Rebuild the image and re-apply when the Decider version you serve changes.
`terraform destroy` removes the stack.

## Additional resources

- [Strands Docker Deploy Documentation](https://strandsagents.com/docs/user-guide/sdk/deploy/deploy_to_docker/)
- [Terraform Documentation](https://www.terraform.io/docs/)
- [Terraform AWS Provider](https://registry.terraform.io/providers/hashicorp/aws/latest/docs)
- [Terraform Google Provider](https://registry.terraform.io/providers/hashicorp/google/latest/docs)
- [Terraform Azure Provider](https://registry.terraform.io/providers/hashicorp/azurerm/latest/docs)

## See also

- Full core-site guide (general Strands agents, more targets):
  [Deploy with Terraform](https://strandsagents.com/docs/user-guide/sdk/deploy/deploy_to_terraform/)
- No SDK Terraform module yet — the strands-decider repo ships CDK stacks
  for [SageMaker](sagemaker.md) and [Lambda](lambda.md). PRs welcome at
  [github.com/strands-agents/strands-decider](https://github.com/strands-agents/strands-decider).
