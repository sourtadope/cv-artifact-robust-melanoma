# Putting the project page on a VPS

The page is plain static files: `index.html`, `paper.pdf` and the `assets/` folder (CSS, JavaScript, fonts, images, data).
It needs no build step, no database and no internet access from the visitor's browser beyond your server.

## 1. Copy the files (from your computer)

    # from the repository root; replace user@your-server
    rsync -av --delete --exclude deploy --exclude build_data.py site/ user@your-server:/tmp/melanoma/
    ssh user@your-server 'sudo mkdir -p /var/www/melanoma && sudo rsync -a --delete /tmp/melanoma/ /var/www/melanoma/'

Without rsync: `scp -r site/* user@your-server:/tmp/melanoma/` and then the same `sudo rsync` (or `sudo cp -r`).

## 2. nginx

    sudo apt install -y nginx          # if it is not installed yet
    sudo cp nginx.conf /etc/nginx/sites-available/melanoma    # edit server_name first
    sudo ln -s /etc/nginx/sites-available/melanoma /etc/nginx/sites-enabled/
    sudo nginx -t && sudo systemctl reload nginx

The site is now at `http://your-domain/` (or `http://SERVER_IP/`).
If the server already hosts another site, use a separate `server_name`
(for example `melanoma.your-domain`) or serve the folder under a sub-path with `location /melanoma/ { alias /var/www/melanoma/; }`.

## 3. HTTPS (recommended)

    sudo apt install -y certbot python3-certbot-nginx
    sudo certbot --nginx -d your-domain

## Updating

After new results: `cd site && python build_data.py` (regenerates `assets/js/data.js`), copy the new `paper.pdf`, and repeat step 1.

## Check locally first

    cd site && python3 -m http.server 8000     # then open http://localhost:8000
