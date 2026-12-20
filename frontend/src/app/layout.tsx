import type { Metadata, Viewport } from "next";
import { Archivo_Black, IBM_Plex_Mono, IBM_Plex_Sans } from "next/font/google";
import "./globals.css";
import { GateShell } from "@/components/Gate";
import { Nav } from "@/components/Nav";
import { PWAControls } from "@/components/PWAControls";
import { Ticker } from "@/components/Ticker";

const BASE_PATH = (process.env.NEXT_PUBLIC_BASE_PATH ?? "").replace(/\/$/, "");

const archivo = Archivo_Black({
  variable: "--font-archivo",
  weight: "400",
  subsets: ["latin"],
});

const plexSans = IBM_Plex_Sans({
  variable: "--font-plex-sans",
  weight: ["400", "500", "600"],
  subsets: ["latin"],
});

const plexMono = IBM_Plex_Mono({
  variable: "--font-plex-mono",
  weight: ["400", "500", "600"],
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "PITCHSIDE — the quant desk for football",
  description:
    "FPL AI assistant: expected-points models, MILP squad optimization and chip planning.",
  applicationName: "PITCHSIDE",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "PITCHSIDE",
  },
};

export const viewport: Viewport = {
  themeColor: "#0d0d0d",
  colorScheme: "dark",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${archivo.variable} ${plexSans.variable} ${plexMono.variable} h-full antialiased`}
    >
      <head>
        <link rel="manifest" href={`${BASE_PATH}/manifest.webmanifest`} />
        <link rel="icon" href={`${BASE_PATH}/icons/pitchside-192.png`} type="image/png" />
        <link
          rel="apple-touch-icon"
          sizes="180x180"
          href={`${BASE_PATH}/icons/apple-touch-icon.png`}
        />
        <meta name="mobile-web-app-capable" content="yes" />
        <meta name="apple-mobile-web-app-capable" content="yes" />
        <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
      </head>
      <body className="min-h-full flex flex-col">
        <Ticker />
        <Nav />
        <PWAControls />
        <main className="mx-auto w-full max-w-[1280px] flex-1 px-4 pb-20 pt-6 sm:px-6">
          <GateShell>{children}</GateShell>
        </main>
        <footer className="border-t border-hairline-soft">
          <div className="mx-auto w-full max-w-[1280px] px-4 py-4 sm:px-6">
            <div className="flex items-center justify-between">
              <span className="microlabel">PITCHSIDE / FPL QUANT DESK</span>
              <span className="microlabel">MODELS, NOT VIBES</span>
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-ink-dim">
              PITCHSIDE is an unofficial, open-source tool and is not affiliated with
              the Premier League or FPL.{" "}
              <a
                href="https://github.com/bjarkiSigur7/fpl-ai-assistant"
                target="_blank"
                rel="noopener noreferrer"
                className="underline decoration-hairline underline-offset-2 hover:text-ink-mid"
              >
                Source on GitHub
              </a>{" "}
              · MIT License.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
