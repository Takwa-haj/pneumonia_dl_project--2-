# 🚀 Guide de Déploiement — PneumoCheck Streamlit

## Option 1 : Streamlit Cloud (Gratuit & Recommandé)

### Étape 1 : Préparer le dépôt GitHub
```bash
# Assurez-vous que votre repo contient:
# - app/app.py
# - app/requirements.txt
# - models/ (ou un lien vers le modèle)
# - assets/

git add .
git commit -m "Ready for Streamlit Cloud deployment"
git push origin main
```

### Étape 2 : Déployer sur Streamlit Cloud
1. Allez sur [share.streamlit.io](https://share.streamlit.io)
2. Connectez votre compte GitHub
3. Cliquez sur "New app"
4. Sélectionnez votre dépôt `pneumonia_dl_project`
5. Spécifiez le fichier principal : `app/app.py`
6. Cliquez sur "Deploy"

### Étape 3 : Configuration avancée
Dans les paramètres avancés :
- **Python version** : 3.10
- **Secrets** : Ajoutez vos clés API si nécessaire

> ⚠️ **Important** : Le modèle est trop lourd pour GitHub (>100MB). 
> Utilisez Git LFS ou stockez-le sur Google Drive / AWS S3 et téléchargez-le au démarrage.

---

## Option 2 : Docker (Local & Serveur)

### Construction de l'image
```bash
docker build -t pneumocheck:latest .
```

### Exécution
```bash
docker run -p 8501:8501 pneumocheck:latest
```

### Accès
Ouvrez votre navigateur sur : [http://localhost:8501](http://localhost:8501)

---

## Option 3 : Heroku

### Prérequis
```bash
# Installer Heroku CLI
# Se connecter
heroku login
```

### Déploiement
```bash
# Créer l'application
heroku create pneumocheck-app

# Ajouter buildpacks
heroku buildpacks:add heroku/python
heroku buildpacks:add --index 1 heroku-community/apt

# Déployer
git push heroku main

# Ouvrir
heroku open
```

---

## Option 4 : AWS EC2 / GCP / Azure

### Instance recommandée
- **Type** : t3.medium (2 vCPU, 4GB RAM) minimum
- **OS** : Ubuntu 22.04 LTS
- **Storage** : 20GB SSD

### Installation sur le serveur
```bash
# SSH vers le serveur
ssh -i key.pem ubuntu@<IP>

# Cloner le projet
git clone https://github.com/votre-username/pneumonia_dl_project.git
cd pneumonia_dl_project

# Installer les dépendances
sudo apt update
sudo apt install python3-pip python3-venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Lancer l'application
streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0
```

### Configuration Nginx (Reverse Proxy)
```nginx
server {
    listen 80;
    server_name votre-domaine.com;

    location / {
        proxy_pass http://localhost:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_cache_bypass $http_upgrade;
    }
}
```

### SSL avec Certbot
```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d votre-domaine.com
```

---

## 📊 Monitoring

### Streamlit Cloud
- Analytics intégrés dans le dashboard

### Local/Docker
```bash
# Logs
streamlit run app/app.py --logger.level=debug

# Métriques
# Intégrer prometheus-client pour le monitoring
```

---

## 🔧 Dépannage

| Problème | Solution |
|----------|----------|
| Modèle trop lourd | Utiliser Git LFS ou stockage cloud |
| Mémoire insuffisante | Réduire BATCH_SIZE, utiliser un serveur plus puissant |
| Timeout au démarrage | Précharger le modèle en cache |
| CORS errors | Configurer les headers dans Streamlit |

---

## 📚 Références

- [Streamlit Deployment Docs](https://docs.streamlit.io/streamlit-community-cloud)
- [Docker Best Practices](https://docs.docker.com/develop/dev-best-practices/)
- [Heroku Python Deployment](https://devcenter.heroku.com/articles/getting-started-with-python)
