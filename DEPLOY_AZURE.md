# Deploy to Azure Container Apps (zero cost)

GitHub Actions builds the Docker image on every push to `main` and publishes it to GitHub
Container Registry (free for public images). Azure Container Apps pulls that image, so no paid
Azure Container Registry is created. Container Apps' monthly free allowance (180,000
vCPU-seconds, 360,000 GiB-seconds, 2 million requests) covers a portfolio demo, especially
with scale-to-zero.

## One-time setup (you do this)
1. Create a free Azure account at https://azure.microsoft.com/free (needs a card for identity
   verification; nothing is charged unless you upgrade to pay-as-you-go yourself).
2. Get a free Groq API key at https://console.groq.com/keys (no card).
3. Make the image public once: GitHub → your profile → Packages → `contract-intelligence-rag`
   → Package settings → Change visibility → Public. (Done on 19 Dec 2026.)

If pasting into Cloud Shell does not work, create the app with `--secrets groq-key=placeholder`,
then set the real key in the portal: Container App → Security → Secrets → `groq-key` → Edit,
tick the restart box, Save, and restart the revision:
`az containerapp revision restart -n contract-intelligence -g contract-rag-rg --revision <name>`.

## Deploy (paste into Azure Cloud Shell)
Open portal.azure.com, click the `>_` Cloud Shell icon, choose Bash (the Azure CLI is already there):
```bash
RG=contract-rag-rg
LOC=centralindia
APP=contract-intelligence
IMAGE=ghcr.io/razorvikram/contract-intelligence-rag:latest
read -s -p "Groq API key: " GROQ_KEY; echo

az group create -n $RG -l $LOC
az extension add --name containerapp --upgrade -y
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

az containerapp env create -n contract-env -g $RG -l $LOC
az containerapp create -n $APP -g $RG --environment contract-env --image $IMAGE \
  --ingress external --target-port 8000 --cpu 1.0 --memory 2.0Gi \
  --min-replicas 0 --max-replicas 1 \
  --secrets groq-key=$GROQ_KEY \
  --env-vars LLM_PROVIDER=groq GROQ_API_KEY=secretref:groq-key

az containerapp show -n $APP -g $RG --query properties.configuration.ingress.fqdn -o tsv
```
Open `https://<that address>`. The first request after idle takes about 20–30 s (cold start;
scale-to-zero is what keeps it free). After that it is fast.

## Update after a new push
```bash
az containerapp update -n contract-intelligence -g contract-rag-rg \
  --image ghcr.io/razorvikram/contract-intelligence-rag:latest
```

## Keep it free
- `--min-replicas 0` lets the app sleep when nobody uses it.
- `az containerapp env create` also creates a Log Analytics workspace; its first 5 GB a month
  of logs are free, far more than this app writes.
- Set a budget alert: Portal → Cost Management → Budgets → ₹100, so you hear about any charge.
- To remove everything: `az group delete -n contract-rag-rg`.
