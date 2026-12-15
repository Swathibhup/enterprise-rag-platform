# Re-allow this machine's current public IP on the rag-app ALB (interim EdgeMode=alb).
# Run from the project root when the app link starts timing out (your ISP changed your IP).
$ErrorActionPreference = "Stop"
$region = "us-east-2"
$bucket = aws cloudformation describe-stacks --stack-name rag-bootstrap --region $region `
  --query "Stacks[0].Outputs[?OutputKey=='TemplateBucketName'].OutputValue" --output text
$ip = (Invoke-RestMethod https://checkip.amazonaws.com -TimeoutSec 15).Trim()
aws cloudformation deploy --stack-name rag-app --template-file infra/main.yaml --s3-bucket $bucket `
  --capabilities CAPABILITY_IAM --region $region --no-fail-on-empty-changeset `
  --parameter-overrides "AllowedIngressCidr=$ip/32"
$url = aws cloudformation describe-stacks --stack-name rag-app --region $region `
  --query "Stacks[0].Outputs[?OutputKey=='AppUrl'].OutputValue" --output text
Write-Host "Allowed your current IP. App: $url"
