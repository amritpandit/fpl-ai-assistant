

## Install PITCHSIDE as an app

PITCHSIDE now includes an installable Progressive Web App (PWA) layer on its existing GitHub Pages site. On Android, open the site in Chrome and use **Install app** or the browser menu's **Install app / Add to Home screen** action. On iPhone or iPad, open it in Safari, tap **Share**, then **Add to Home Screen**.

The app shell, previously visited pages and public model JSON are cached for offline access. When offline, the site can show the last saved model bundle; those results may be stale until the device reconnects. Private API requests, credentials and mutations are deliberately excluded from the service-worker cache. This is a web app install, not a native APK. See [docs/PWA.md](docs/PWA.md) for setup and offline details.
