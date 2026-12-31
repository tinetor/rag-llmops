# Deployment on Google Cloud (GPU)

The same stack as on AWS, on a Compute Engine VM with an NVIDIA T4 GPU (the GPU of a free Colab
session; an L4 works too, see the end). The LLM is served by vLLM
(`--profile gpu`); everything else is unchanged: images from GHCR, `scripts/deploy.sh`, a systemd
unit, secrets read at deploy time, no application port exposed.

| AWS | Google Cloud |
|---|---|
| EC2 instance | Compute Engine VM, `n1-standard-4` + 1 × T4 (16 GB), Spot |
| SSM Parameter Store | Secret Manager (`SECRETS=gcp`) |
| Instance role | VM service account with *Secret Manager Secret Accessor* |
| Session Manager port forwarding | SSH through Identity-Aware Proxy (IAP) |
| llama.cpp on CPU (`PROFILE=cpu`) | vLLM on GPU (`PROFILE=gpu`) |

Commands marked **[laptop]** run where the `gcloud` CLI is logged in: the easiest is Cloud Shell
(the `>_` icon in the console), which needs no installation. Commands marked **[VM]** run on the
VM. Replace `PROJECT_ID` and `ZONE`. The examples use the region `europe-west4`.

## 1. Project, APIs and GPU quota

**[laptop]**

```bash
gcloud config set project PROJECT_ID
gcloud services enable compute.googleapis.com secretmanager.googleapis.com iap.googleapis.com
```

New projects usually have **no GPU quota**. In the console, open *IAM & Admin → Quotas & System
Limits*, and request 1 for:

- `GPUs (all regions)`,
- `NVIDIA T4 GPUs` in the region you will use, and
- `Preemptible NVIDIA T4 GPUs` in the same region (Spot VMs count against this one).

Approval can take from minutes to days, so do this first. Zones with T4 GPUs in the region:

```bash
gcloud compute accelerator-types list --filter="name=nvidia-tesla-t4 AND zone~europe-west4"
```

## 2. Secrets

**[laptop]** One secret per Langfuse value. `printf` avoids a trailing newline in the value.

```bash
printf '%s' 'pk-lf-...' | gcloud secrets create rag-llmops-langfuse-public_key --data-file=-
printf '%s' 'sk-lf-...' | gcloud secrets create rag-llmops-langfuse-secret_key --data-file=-
printf '%s' 'https://cloud.langfuse.com' | gcloud secrets create rag-llmops-langfuse-base_url --data-file=-
```

## 3. Service account for the VM

**[laptop]** The VM reads the secrets with its own identity; no key is stored on it.

```bash
gcloud iam service-accounts create rag-llmops-vm --display-name "rag-llmops VM"

SA=rag-llmops-vm@PROJECT_ID.iam.gserviceaccount.com
for name in public_key secret_key base_url; do
  gcloud secrets add-iam-policy-binding "rag-llmops-langfuse-$name" \
    --member "serviceAccount:$SA" --role roles/secretmanager.secretAccessor
done
```

## 4. Firewall: SSH only through IAP

**[laptop]** IAP connects from the range `35.235.240.0/20`. No application port is opened.

```bash
gcloud compute firewall-rules create allow-ssh-from-iap \
  --network default --direction INGRESS --action allow \
  --rules tcp:22 --source-ranges 35.235.240.0/20
```

The `default` network also has a rule that allows SSH from anywhere (`default-allow-ssh`).
Deleting it leaves IAP as the only way in.

## 5. Create the VM

**[laptop]** A Spot VM costs much less, and Google can stop it when it needs the capacity; for a
demo that is used a few hours a week, that is the right trade. GPU VMs cannot live-migrate, hence
`--maintenance-policy TERMINATE`. Use a zone from the list in step 1.

```bash
gcloud compute instances create rag-llmops \
  --zone ZONE \
  --machine-type n1-standard-4 \
  --accelerator type=nvidia-tesla-t4,count=1 \
  --provisioning-model SPOT --instance-termination-action STOP \
  --maintenance-policy TERMINATE \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
  --boot-disk-size 100GB --boot-disk-type pd-balanced \
  --service-account rag-llmops-vm@PROJECT_ID.iam.gserviceaccount.com \
  --scopes cloud-platform
```

If Google stops the Spot VM, start it again with `gcloud compute instances start`; the systemd unit
brings the stack up. If no T4 is available in the zone at that moment, try another zone.

If the image family is not found, list the current Ubuntu images with
`gcloud compute images list --filter="family~ubuntu-2404"`.

Connect:

```bash
gcloud compute ssh rag-llmops --zone ZONE --tunnel-through-iap
```

## 6. NVIDIA driver, Docker and the container toolkit

**[VM]** NVIDIA driver, with Google's installation script. It reboots the VM; after the reboot,
connect again and run the same command to finish.

```bash
curl -L https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz --output cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver
# after the reboot:
sudo python3 cuda_installer.pyz install_driver
nvidia-smi        # should list the T4
```

Docker, and the NVIDIA Container Toolkit so containers can use the GPU:

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Log out and in again (for the `docker` group), then check that a container sees the GPU:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

## 7. Code, settings and the PDF

**[VM]**

```bash
git clone https://github.com/tinetor/rag-llmops.git ~/rag-llmops
sudo cp ~/rag-llmops/deploy/rag-llmops.env.gcp-example /etc/rag-llmops.env
mkdir -p ~/rag-llmops/data
```

`/etc/rag-llmops.env` holds the host settings (not secrets): `PROFILE=gpu`, `SECRETS=gcp`,
`LLM_MODEL` (the model vLLM serves; the app sends the same name), `LLM_MAX_LEN` and `LLM_DTYPE`
(`half` on a T4, which has no bfloat16).

**[laptop]** Copy the regulation PDF:

```bash
gcloud compute scp ai_act.pdf rag-llmops:~/rag-llmops/data/ai_act.pdf --zone ZONE --tunnel-through-iap
```

## 8. First deploy and the index

**[VM]**

```bash
cd ~/rag-llmops
./scripts/deploy.sh
```

The first run downloads the images and the model weights (vLLM can take several minutes before
it reports healthy). It ends with "Not ready after 5 minutes. Has the ingestion job run?": the
index does not exist yet. Build it with the images of the commit that is running:

```bash
APP_TAG=$(git rev-parse HEAD) docker compose run --rm ingestion
./scripts/deploy.sh
```

`APP_TAG` matters: without it, Compose uses the `latest` image, which can be older than the
commit that is checked out.

Optional end-to-end check (one real question):

```bash
SMOKE=1 ./scripts/deploy.sh
```

## 9. Start on boot

**[VM]**

```bash
sed "s/YOUR_USER/$USER/g" deploy/rag-llmops-gcp.service | sudo tee /etc/systemd/system/rag-llmops.service
sudo systemctl daemon-reload
sudo systemctl enable rag-llmops
```

## 10. Open the UI

**[laptop]** The API and the UI listen on `127.0.0.1` on the VM. An SSH tunnel through IAP reaches
them without opening any port:

```bash
gcloud compute ssh rag-llmops --zone ZONE --tunnel-through-iap -- -N -L 7860:localhost:7860
```

Then open http://localhost:7860. Use `-L 8080:localhost:8080` for the API.

## Operations

| Task | Command |
|---|---|
| Deploy the latest commit on main | `gcloud compute ssh rag-llmops --zone ZONE --tunnel-through-iap --command "cd rag-llmops && ./scripts/deploy.sh"` |
| Deploy or roll back to a commit | same, with `./scripts/deploy.sh <commit-sha>` |
| Rebuild the index | **[VM]** `APP_TAG=$(git rev-parse HEAD) docker compose run --rm ingestion` |
| Change the model | **[VM]** edit `LLM_MODEL` in `/etc/rag-llmops.env`, then `./scripts/deploy.sh` |
| vLLM logs | **[VM]** `docker compose --profile gpu logs vllm --tail 50` |
| Stop paying for the GPU | **[laptop]** `gcloud compute instances stop rag-llmops --zone ZONE` |
| Start again | **[laptop]** `gcloud compute instances start rag-llmops --zone ZONE` (systemd brings the stack up) |

## Costs

- A running GPU VM is billed by the second, including idle time. Stop it when it is not in use;
  a stopped VM still pays for its disk.
- Set a budget alert (*Billing → Budgets & alerts*) before creating the VM.
- Check the current price of `n1-standard-4` with one T4 (Spot and on-demand) in your region with
  the Google Cloud pricing calculator.

## Model settings

`LLM_MODEL=Qwen/Qwen3-4B-Instruct-2507` is the model chosen in the evaluation (see
[EVALUATION.md](EVALUATION.md)): 0.71 on the v2 dataset against 0.78 for Claude Haiku, in fp16
on one T4 in Colab.

- `LLM_MAX_LEN=8192` caps the context so vLLM's KV cache fits the T4's 16 GB next to the 8 GB of
  weights. Prompts with whole articles are about 4,000 tokens. The model supports much longer
  contexts, which vLLM would otherwise try to reserve memory for.
- `LLM_DTYPE=half`: the T4 has no bfloat16, the format the weights ship in.

**On an L4 instead** (`g2-standard-4`, 24 GB, faster, more expensive): request the `NVIDIA L4 GPUs`
quota, create the VM with `--machine-type g2-standard-4` and no `--accelerator` flag (the GPU comes
with the machine type), and set `LLM_MAX_LEN=16384`, `LLM_DTYPE=auto`.
