# Deploy on AWS EC2

**Cost first:** free tier and prices depend on your account and region. Check the AWS pricing page. Public IPv4, disk and running instances can all bill.

1. Billing > Budgets > create a monthly budget (e.g. $5) with an email alert. An alert does not stop spending.
2. Push this project to GitHub.
3. EC2 > Launch instance: Ubuntu 24.04, a 2 GB RAM type (t3.small), 20 GB disk, new key pair.
4. Security group: port 22 from your IP only, port 8501 from your IP (or anywhere for a short demo). Keep 8000 closed.
5. Connect: `ssh -i key.pem ubuntu@<PUBLIC_IP>`
6. Run:
```
sudo apt update && sudo apt install -y docker.io docker-compose-v2 git
git clone <YOUR_REPO_URL> churn && cd churn
sudo docker compose up -d --build
```
7. Open `http://<PUBLIC_IP>:8501`.
8. Auto deploy (optional): add repo variable `DEPLOY=true` and secrets `EC2_HOST`, `EC2_KEY`. GitHub runners need port 22 open to them, so this is less secure; prefer manual deploy for a demo.

**Shut down:** `sudo docker compose down`, then EC2 > Terminate instance. Check that no volumes or Elastic IPs remain.
