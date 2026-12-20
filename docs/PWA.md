# PITCHSIDE installable app and offline mode

PITCHSIDE is published as a Progressive Web App (PWA) through the existing GitHub Pages static export. It remains the same Next.js frontend and the same Python model pipeline; this layer adds the browser installation experience and a carefully scoped offline cache.

## Install on Android

1. Open the published PITCHSIDE site in Chrome.
2. Use the **Install app** prompt in the status strip, or open Chrome's menu and choose **Install app** / **Add to Home screen**.
3. Launch PITCHSIDE from the new home-screen icon. It opens in a standalone app window.

The browser controls whether it presents the install prompt. If no prompt appears, first open the site in Chrome while online and use the browser menu.

## Install on iPhone or iPad

1. Open the published site in Safari.
2. Tap **Share**.
3. Choose **Add to Home Screen**, then confirm.

## Offline behaviour and data freshness

- The service worker caches the app shell, icons, previously visited pages, and public JSON files under the site's data/ directory.
- Public model data is network-first: a successful online response replaces the cached copy; offline, the last successfully saved copy is returned.
- Previously visited pages can open offline. A page never visited on that device may show the offline fallback until the device reconnects.
- The status strip reports when the browser is offline. Cached model data is not live and may be stale; reconnect to refresh.
- The service worker deliberately excludes API paths, non-GET requests, cross-origin resources, and user credentials. It does not cache personalized backend responses or perform any trading/financial transaction.

## Deployment

The existing deploy-pages.yml workflow builds the frontend with NEXT_PUBLIC_STATIC=1 and NEXT_PUBLIC_BASE_PATH=/fpl-ai-assistant (unless a Pages base-path override is configured). The service worker is registered at that base path and scoped only to the PITCHSIDE site, so it does not take control of other websites on the domain.

This is a browser-installable PWA, not a native Android APK and not a Play Store release. No model, data-generation, backend, database, or GitHub Actions schedule is changed by the PWA layer.
