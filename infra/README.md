# AWS deployment (CloudFormation)

Two stacks, deployed in this order:

| Stack | Template | What it creates |
|---|---|---|
| `rag-bootstrap` | `bootstrap.yaml` | ECR repository for the API image (immutable tags, scan on push) and a private bucket for packaged templates |
| `rag-app` | `main.yaml` | Everything else (below) |

> **Region:** your AWS Organization's SCP denies every region except **us-east-2**, so both stacks deploy there.

## Architecture (`main.yaml`)

```
Browser ──HTTPS──► CloudFront (Shield Standard, TLS, security headers)
                     ├── /*            → S3 frontend bucket (Origin Access Control, private)
                     └── /query* /upload /index /documents* /jobs/* /dashboard/* /health /docs*
                           → VPC origin (private) → internal ALB (requires X-Origin-Verify secret header)
                                 → ECS Fargate tasks in private subnets (autoscale 1–3 on CPU)
                                     ├── EFS  /app/data   (FAISS index, chunks, manifest; shared by all tasks)
                                     ├── RDS Postgres 18 (indexing jobs, audit events; TLS forced)
                                     ├── ElastiCache Valkey (rate limits, query cache, indexing lock; TLS + AUTH)
                                     ├── S3 uploads bucket (archived originals, KMS, versioned)
                                     ├── OpenAI (embeddings + answers) via NAT
                                     └── Bedrock Claude Haiku (fallback when OpenAI fails)
CloudWatch Logs (KMS) + metric filters + alarms + dashboard ──► SNS topic (optional email)
```

How this differs from the original sketch:
- **The frontend is served from S3 + CloudFront** rather than a second Fargate service. It's cheaper and has nothing to patch.
- **The ALB is internal.** Only CloudFront can reach it, through a VPC origin plus a secret header, so the API can't be hit directly from the internet.
- **No API Gateway.** Its 29 s timeout would break streaming answers, and CloudFront + ALB already cover routing, TLS and DDoS protection.
- **Uploads are processed asynchronously** (`POST /upload` → 202 + `job_id`, then `GET /jobs/{id}`). This is because CloudFront cuts origin requests off after 60 s.
- **WAF is not included.** CloudFront web ACLs must be created in us-east-1, which the SCP blocks. Shield Standard still applies.

## Account prerequisites (found during the first deploy)

| Blocker | Fix |
|---|---|
| CloudFront: *"Your account must be verified before you can add new CloudFront resources"* | Open an AWS Support case (Account and billing → free) quoting that message. Until it's resolved, deploy with **`EdgeMode=alb`** (below). |
| AWS **free plan**: RDS backup retention is capped | `DbBackupRetentionDays` defaults to 1; raise it after upgrading the plan. |
| First use of ECS/ELB/ElastiCache/RDS in the account (service-linked role race) | Pre-create the roles once: `aws iam create-service-linked-role --aws-service-name <ecs / elasticloadbalancing / elasticache / rds / ecs.application-autoscaling>.amazonaws.com` |

### Interim mode: `EdgeMode=alb`

There's no CloudFront in this mode:
- The ALB becomes internet-facing on plain HTTP and serves the UI and API itself.
- Its security group admits only `AllowedIngressCidr`, which should be your IP/32.
- Because traffic is not encrypted, only use it from a network you trust.
- **If your ISP changes your IP, the link stops answering (it times out).** Re-run the deploy with the new `AllowedIngressCidr` (shown below).

Once CloudFront is verified, switch back with one update. The ALB is replaced and it becomes internal again:

```powershell
aws cloudformation deploy --stack-name rag-app --template-file infra/main.yaml --s3-bucket $bucket `
  --capabilities CAPABILITY_IAM --region us-east-2 --parameter-overrides EdgeMode=cloudfront
```

Update the allow-list when your IP changes:

```powershell
$ip = (Invoke-RestMethod https://checkip.amazonaws.com).Trim()
aws cloudformation deploy --stack-name rag-app --template-file infra/main.yaml --s3-bucket $bucket `
  --capabilities CAPABILITY_IAM --region us-east-2 --parameter-overrides "AllowedIngressCidr=$ip/32"
```

## Deploy

```powershell
# 1. bootstrap
aws cloudformation deploy --stack-name rag-bootstrap --template-file infra/bootstrap.yaml --region us-east-2
$repo   = aws cloudformation describe-stacks --stack-name rag-bootstrap --region us-east-2 --query "Stacks[0].Outputs[?OutputKey=='RepositoryUri'].OutputValue" --output text
$bucket = aws cloudformation describe-stacks --stack-name rag-bootstrap --region us-east-2 --query "Stacks[0].Outputs[?OutputKey=='TemplateBucketName'].OutputValue" --output text

# 2. image (tags are immutable: use a new tag per build)
$tag = Get-Date -Format "yyyyMMdd-HHmm"
aws ecr get-login-password --region us-east-2 | docker login --username AWS --password-stdin $repo.Split('/')[0]
docker build -t "${repo}:$tag" .
docker push "${repo}:$tag"

# 3. main stack (template > 51 KB, so it goes through the bucket)
aws cloudformation deploy --stack-name rag-app --template-file infra/main.yaml --s3-bucket $bucket `
  --capabilities CAPABILITY_IAM --region us-east-2 `
  --parameter-overrides ImageUri="${repo}:$tag" AlertEmail=you@example.com

# 4. frontend
$fe = aws cloudformation describe-stacks --stack-name rag-app --region us-east-2 --query "Stacks[0].Outputs[?OutputKey=='FrontendBucketName'].OutputValue" --output text
$cf = aws cloudformation describe-stacks --stack-name rag-app --region us-east-2 --query "Stacks[0].Outputs[?OutputKey=='DistributionId'].OutputValue" --output text
aws s3 sync frontend/ "s3://$fe/" --delete
aws cloudfront create-invalidation --distribution-id $cf --paths "/*"
```

## After the first deploy

1. **Set the OpenAI key.** The stack creates the secret with a placeholder value:
   ```powershell
   $arn = aws cloudformation describe-stacks --stack-name rag-app --region us-east-2 --query "Stacks[0].Outputs[?OutputKey=='OpenAIKeySecretArn'].OutputValue" --output text
   aws secretsmanager put-secret-value --secret-id $arn --secret-string "<your key>" --region us-east-2
   aws ecs update-service --cluster <ClusterName> --service <ServiceName> --force-new-deployment --region us-east-2
   ```
2. **Get the admin API key.** The stack generates it; paste it into the UI's API-key box:
   ```powershell
   $arn = aws cloudformation describe-stacks --stack-name rag-app --region us-east-2 --query "Stacks[0].Outputs[?OutputKey=='AdminApiKeySecretArn'].OutputValue" --output text
   aws secretsmanager get-secret-value --secret-id $arn --region us-east-2 --query SecretString --output text
   ```
3. **Bedrock fallback.** Make sure Anthropic Claude Haiku is enabled under *Bedrock → Model access* in us-east-2. You can also set `BedrockFallbackModel=""` to turn the fallback off.
4. **Alert email.** If you set `AlertEmail`, confirm the SNS subscription email.

## Updating

- **App code:** build and push a new tag, then re-run step 3 with the new `ImageUri`. The ECS deployment circuit breaker rolls back automatically if the new tasks fail health checks.
- **UI:** re-run step 4.

## Cost (us-east-2, lean defaults, approximate per month)

| Item | ≈ USD |
|---|---|
| Fargate 1 vCPU / 6 GB, 1 task, 24×7 | 40 |
| NAT gateway (1) + light data | 35 |
| ALB | 18 |
| RDS db.t4g.micro + 20 GB gp3 | 15 |
| ElastiCache cache.t4g.micro | 12 |
| CloudFront, S3, EFS, CloudWatch, Secrets Manager, KMS | 5–10 |
| **Total** (excluding OpenAI/Bedrock usage) | **~125** |

## Security posture and accepted cfn-guard deviations

Both templates pass cfn-lint cleanly. These cfn-guard registry rules still flag, by design:

| Rule | Why it's accepted |
|---|---|
| `S3_BUCKET_SSL_REQUESTS_ONLY` | False positive. The rule only matches a literal `Resource: "*"`, but every bucket policy already denies `aws:SecureTransport=false` on the bucket's own ARN. |
| `S3_BUCKET_LOGGING_ENABLED` (LogsBucket, TemplateBucket) | The logs bucket can't log to itself; the template bucket holds no data. |
| `S3_BUCKET_DEFAULT_LOCK_ENABLED`, `S3_BUCKET_REPLICATION_ENABLED` | Object Lock and cross-region replication aren't possible with one allowed region, and are out of scope for the lean tier. |
| `RDS_MULTI_AZ_SUPPORT` | Lean tier. Set `MultiAZ: true` for production. Automated backups and snapshot-on-delete are on. |
| `NO_UNRESTRICTED_ROUTE_TO_IGW` | The public subnets need it for the NAT gateway. Nothing else runs in them, and no subnet assigns public IPs. |
| `IAM_NO_INLINE_POLICY_CHECK` | Inline policies are scoped to this stack's resources (least privilege). |

## Known limitations

- If a task is replaced in the middle of indexing, that job stays `running`. Re-upload the file.
- One NAT gateway in one AZ. If that AZ fails, the tasks lose outbound access (OpenAI). Add a second NAT for higher availability.
- **Tear-down:** `aws cloudformation delete-stack --stack-name rag-app`. The RDS instance has deletion protection and the uploads bucket, RDS snapshot, KMS key and ECR repository are retained, so remove them manually if you really mean to.
