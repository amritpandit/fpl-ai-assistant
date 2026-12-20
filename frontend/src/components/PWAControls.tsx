"use client";

import { useEffect, useState, useSyncExternalStore } from "react";

const BASE_PATH = (process.env.NEXT_PUBLIC_BASE_PATH ?? "").replace(/\/$/, "");
const IS_STATIC = process.env.NEXT_PUBLIC_STATIC === "1";

type InstallPromptEvent = Event & {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
};

function subscribeOnline(onChange: () => void): () => void {
  window.addEventListener("online", onChange);
  window.addEventListener("offline", onChange);
  return () => {
    window.removeEventListener("online", onChange);
    window.removeEventListener("offline", onChange);
  };
}

function getOnlineSnapshot(): boolean {
  return navigator.onLine;
}

function subscribeStandalone(onChange: () => void): () => void {
  const media = window.matchMedia("(display-mode: standalone)");
  media.addEventListener("change", onChange);
  window.addEventListener("appinstalled", onChange);
  return () => {
    media.removeEventListener("change", onChange);
    window.removeEventListener("appinstalled", onChange);
  };
}

function getStandaloneSnapshot(): boolean {
  return (
    window.matchMedia("(display-mode: standalone)").matches ||
    (window.navigator as Navigator & { standalone?: boolean }).standalone === true
  );
}

function getAppleMobileSnapshot(): boolean {
  return (
    /iPad|iPhone|iPod/.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1)
  );
}

const subscribeNever = () => () => {};
const getServerOnlineSnapshot = () => true;
const getServerFalseSnapshot = () => false;

export function PWAControls() {
  const online = useSyncExternalStore(
    subscribeOnline,
    getOnlineSnapshot,
    getServerOnlineSnapshot,
  );
  const installed = useSyncExternalStore(
    subscribeStandalone,
    getStandaloneSnapshot,
    getServerFalseSnapshot,
  );
  const appleMobile = useSyncExternalStore(
    subscribeNever,
    getAppleMobileSnapshot,
    getServerFalseSnapshot,
  );
  const iosHelp = appleMobile && !installed;

  const [serviceWorkerReady, setServiceWorkerReady] = useState(false);
  const [installPrompt, setInstallPrompt] = useState<InstallPromptEvent | null>(null);

  useEffect(() => {
    let active = true;
    const handleInstallPrompt = (event: Event) => {
      event.preventDefault();
      setInstallPrompt(event as InstallPromptEvent);
    };
    const handleInstalled = () => setInstallPrompt(null);

    window.addEventListener("beforeinstallprompt", handleInstallPrompt);
    window.addEventListener("appinstalled", handleInstalled);

    if (IS_STATIC && "serviceWorker" in navigator) {
      navigator.serviceWorker
        .register(`${BASE_PATH}/sw.js`, {
          scope: `${BASE_PATH}/`,
          updateViaCache: "none",
        })
        .then(async () => {
          await navigator.serviceWorker.ready;
          if (active) setServiceWorkerReady(true);
        })
        .catch((error: unknown) => {
          console.warn("PITCHSIDE offline support could not be initialized.", error);
        });
    }

    return () => {
      active = false;
      window.removeEventListener("beforeinstallprompt", handleInstallPrompt);
      window.removeEventListener("appinstalled", handleInstalled);
    };
  }, []);

  const install = async () => {
    const deferred = installPrompt;
    if (!deferred) return;
    try {
      await deferred.prompt();
      await deferred.userChoice;
    } catch (error) {
      console.warn("PITCHSIDE installation was not completed.", error);
    } finally {
      setInstallPrompt(null);
    }
  };

  const status = !online
    ? "OFFLINE · LAST SAVED DATA"
    : serviceWorkerReady
      ? "ONLINE · OFFLINE CACHE ACTIVE"
      : "ONLINE";

  return (
    <aside className="border-b border-hairline-soft bg-bg/90" aria-label="App status and installation">
      <div className="mx-auto flex min-h-9 w-full max-w-[1280px] items-center justify-between gap-3 px-4 sm:px-6">
        <span className="flex min-w-0 items-center gap-2 font-mono text-[9px] tracking-[0.1em] text-ink-dim sm:text-[10px]" role="status" aria-live="polite">
          <span
            aria-hidden="true"
            className={`h-1.5 w-1.5 shrink-0 rounded-full ${online ? "bg-pitch" : "bg-warn"}`}
          />
          <span className="truncate">{status}</span>
        </span>

        {installPrompt && !installed ? (
          <button
            type="button"
            onClick={() => void install()}
            className="hit relative shrink-0 rounded border border-pitch/60 px-2.5 py-1 font-mono text-[9px] font-semibold tracking-[0.12em] text-pitch-bright transition-colors hover:bg-pitch/10 sm:text-[10px]"
          >
            INSTALL APP
          </button>
        ) : iosHelp ? (
          <span className="shrink-0 font-mono text-[9px] tracking-[0.05em] text-ink-dim sm:text-[10px]">
            iOS: SHARE → ADD TO HOME SCREEN
          </span>
        ) : installed ? (
          <span className="shrink-0 font-mono text-[9px] tracking-[0.1em] text-pitch-bright sm:text-[10px]">
            APP MODE
          </span>
        ) : IS_STATIC ? (
          <span className="shrink-0 font-mono text-[9px] tracking-[0.05em] text-ink-dim sm:text-[10px]">
            BROWSER MENU → INSTALL APP
          </span>
        ) : null}
      </div>
    </aside>
  );
}
