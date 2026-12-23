import { z } from "zod";
import { File, videoMeta } from "@inferencesh/app";
import { bundle } from "@remotion/bundler";
import {
  renderMedia,
  selectComposition,
  ensureBrowser,
} from "@remotion/renderer";
import { dirname, join } from "node:path";
import { homedir, tmpdir } from "node:os";
import { randomUUID } from "node:crypto";
import { writeFileSync, mkdirSync, rmSync } from "node:fs";

export const RunInput = z.object({
  code: z
    .string()
    .describe(
      "React component TSX code. Export a component (default or named). " +
        "Can import from 'remotion' (useCurrentFrame, useVideoConfig, spring, interpolate, AbsoluteFill, Sequence, etc.) " +
        "and 'react'. Receives inputProps as component props."
    ),
  composition_id: z
    .string()
    .default("Main")
    .describe("Composition ID to render"),
  props: z
    .record(z.string(), z.any())
    .default({})
    .describe("Props passed to the component"),
  width: z.number().default(1920).describe("Video width in pixels"),
  height: z.number().default(1080).describe("Video height in pixels"),
  fps: z.number().default(30).describe("Frames per second"),
  duration_seconds: z
    .number()
    .default(5)
    .describe("Video duration in seconds"),
  codec: z
    .enum(["h264", "h265", "vp8", "vp9", "gif", "prores"])
    .default("h264")
    .describe("Output codec"),
});

export const RunOutput = z.object({
  video: z.any().describe("Rendered video file"),
});

// Normalize user-submitted code: fix smart quotes, unescape double-encoded JSON strings
function normalizeCode(code) {
  // Replace smart/curly quotes with straight quotes (common from copy-paste)
  let result = code
    .replace(/[\u2018\u2019]/g, "'")   // ' ' → '
    .replace(/[\u201C\u201D]/g, '"');   // " " → "

  // If the string has no real newlines, it was likely double-escaped in transit
  // (e.g. JSON-stringified twice). Unescape common sequences.
  if (!result.includes("\n")) {
    result = result
      .replace(/\\n/g, "\n")
      .replace(/\\t/g, "\t")
      .replace(/\\"/g, '"');
  }

  return result;
}

// The app's code dir (and its node_modules) is read-only to it: Chrome goes
// next to the Hugging Face cache, shared by every process of the app, and
// each render's files to /tmp.
export class App {
  async setup() {
    this.appDir = import.meta.dirname;
    // Remotion downloads Chrome next to the package.json above the working
    // directory (node_modules/.remotion), or to .remotion in it when there is
    // none: a dir of its own beside HF_HOME has none above it. ensureBrowser()
    // returns the executable's path (local-puppeteer-browser), which every
    // render is given, so none looks in node_modules again.
    const hfHome = process.env.HF_HOME || join(homedir(), ".cache", "huggingface");
    const browserDir = join(dirname(hfHome.replace(/\/+$/, "")), "remotion");
    mkdirSync(browserDir, { recursive: true });
    const cwd = process.cwd();
    console.log("Downloading Chrome Headless Shell...");
    let status;
    try {
      process.chdir(browserDir);
      status = await ensureBrowser();
    } finally {
      process.chdir(cwd);
    }
    this.browserExecutable = status && "path" in status ? status.path : null;
    console.log(`Browser ready: ${this.browserExecutable}`);
  }

  async run(input) {
    const {
      code,
      composition_id,
      props,
      width,
      height,
      fps,
      duration_seconds,
      codec,
    } = input;

    const durationInFrames = Math.round(duration_seconds * fps);

    // The user's code goes to /tmp; webpack resolves remotion and react
    // from the app's node_modules (webpackOverride below).
    const renderDir = join(tmpdir(), `remotion-render-${randomUUID()}`);
    mkdirSync(renderDir, { recursive: true });

    try {
    const codeContent = normalizeCode(code);
    writeFileSync(join(renderDir, "UserComp.tsx"), codeContent);

    const entryCode = `
import { registerRoot } from "remotion";
import React from "react";
import { Composition } from "remotion";
import * as UserModule from "./UserComp";

// Smart export detection: prefer default, fall back to first named export
let UserComp = UserModule.default;
if (typeof UserComp === "undefined") {
  const namedExports = Object.keys(UserModule).filter(k => k !== "default" && typeof UserModule[k] === "function");
  if (namedExports.length > 0) {
    UserComp = UserModule[namedExports[0]];
    console.log("Using named export: " + namedExports[0]);
  }
}

if (typeof UserComp === "undefined") {
  throw new Error(
    "No component found. Your code must export a React component.\\n\\n" +
    "Example:\\n" +
    "  export const MyComponent = () => { ... }\\n" +
    "  // or\\n" +
    "  export default MyComponent;"
  );
}

const Root: React.FC = () => {
  return (
    <Composition
      id="${composition_id}"
      component={UserComp}
      width={${width}}
      height={${height}}
      fps={${fps}}
      durationInFrames={${durationInFrames}}
      defaultProps={${JSON.stringify(props)}}
    />
  );
};

registerRoot(Root);
`;
    writeFileSync(join(renderDir, "index.tsx"), entryCode);

    console.log(`Bundling composition "${composition_id}" (${width}x${height} @ ${fps}fps, ${duration_seconds}s)...`);
    const appModules = join(this.appDir, "node_modules");
    const bundleLocation = await bundle({
      entryPoint: join(renderDir, "index.tsx"),
      // Its root (and webpack's cache, which would go in the app's
      // node_modules) is the render's dir; the cache is no use across renders.
      rootDir: renderDir,
      enableCaching: false,
      webpackOverride: (config) => ({
        ...config,
        resolve: {
          ...config.resolve,
          modules: [...(config.resolve?.modules ?? ["node_modules"]), appModules],
        },
      }),
    });
    console.log("Bundle complete");

    const composition = await selectComposition({
      serveUrl: bundleLocation,
      id: composition_id,
      inputProps: props,
      browserExecutable: this.browserExecutable,
    });

    const ext = codec === "gif" ? "gif" : codec === "prores" ? "mov" : "mp4";
    const outputPath = join(tmpdir(), `${randomUUID()}.${ext}`);

    console.log(`Rendering ${durationInFrames} frames (${codec})...`);
    await renderMedia({
      composition,
      serveUrl: bundleLocation,
      codec,
      outputLocation: outputPath,
      inputProps: props,
      browserExecutable: this.browserExecutable,
    });
    console.log("Render complete");

    const resolution =
      height <= 720 ? "720p" : height <= 1080 ? "1080p" : "4k";

    return {
      video: File.fromPath(outputPath),
      output_meta: {
        outputs: [videoMeta({ resolution, seconds: duration_seconds, fps })],
      },
    };
    } finally {
      // Clean up temp render directory
      rmSync(renderDir, { recursive: true, force: true });
    }
  }
}
