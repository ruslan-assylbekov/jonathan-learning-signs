/**
 * The live stage every mode shares: camera, hand model, socket, render loop.
 *
 * A mode (Learn, Spell, Type) says what the server should work on and what to
 * do with its answers; the stage owns everything with a lifetime -- the camera
 * stream, the detector, the connection -- so switching tabs never restarts
 * them. Every decision about a sign is the backend's (CLAUDE.md 6.1).
 */

import type { HandLandmarker } from "@mediapipe/tasks-vision";
import { startCamera, type CameraStream } from "../camera";
import { errorText, isDemoLabel, targetName } from "../i18n";
import { createLandmarker, detectHand, type DetectedHand } from "../landmarker";
import { clearOverlay, drawHand, resizeOverlay } from "../overlay";
import {
  PracticeSocket,
  type EvalMessage,
  type Hint,
  type LetterMessage,
  type SessionTarget,
  type SuccessMessage,
} from "../ws-client";

export interface Letter {
  id: number;
  symbol: string;
  sort_order: number;
}

export interface Mode {
  /** What the server should work on now; null leaves the session stopped. */
  readonly target: SessionTarget | null;
  onEval(message: EvalMessage): void;
  onSuccess(message: SuccessMessage): void;
  onLetter(message: LetterMessage): void;
  /** Shown in the mode's panel; the stage itself only reports status. */
  onError(text: string): void;
  /** Which fingers to flag on the skeleton, and whether the hand is right. */
  overlay(): { hints: Hint[]; correct: boolean };
  /** The tab became visible, or stopped being; timers and keys follow it. */
  enter(): void;
  leave(): void;
}

export class Stage {
  private readonly video = element<HTMLVideoElement>("video");
  private readonly canvas = element<HTMLCanvasElement>("overlay");
  private readonly startButton = element<HTMLButtonElement>("start");
  private readonly status = element<HTMLElement>("status");
  private readonly detected = element<HTMLElement>("detected");
  private readonly stats = element<HTMLElement>("stats");

  private mode: Mode | null = null;
  private camera: CameraStream | null = null;
  private landmarker: HandLandmarker | null = null;
  private socket: PracticeSocket | null = null;
  private running = false;
  private lastFrameAt = 0;
  private fps = 0;
  /** Frame size the server was last told about in a start message. */
  private frameWidth = 0;
  private frameHeight = 0;

  /**
   * @param token JWT from signing in; sent as the socket's first message.
   * @param onSessionEnded called when the server rejects the token -- it
   *   expired, or the secret changed -- so the page can ask to sign in again.
   */
  constructor(
    private readonly token: string,
    private readonly onSessionEnded: () => void,
  ) {
    this.startButton.addEventListener("click", () => void this.toggle());
  }

  get live(): boolean {
    return this.running;
  }

  enable(): void {
    this.startButton.disabled = false;
    say(this.status, "Ready. Start the camera when you are.");
  }

  /** Make `mode` the one the server works for, from the next frame on. */
  use(mode: Mode): void {
    this.mode = mode;
    this.retarget();
  }

  /** Tell the server the current mode's target; modes call it when it changes. */
  retarget(): void {
    if (!this.socket || !this.camera) return;
    const target = this.mode?.target ?? null;
    if (target) this.socket.start(target, this.frameWidth, this.frameHeight);
    else this.socket.stop();
  }

  private async toggle(): Promise<void> {
    if (this.running) {
      this.teardown();
      return;
    }
    await this.launch();
  }

  private async launch(): Promise<void> {
    this.startButton.disabled = true;
    try {
      if (!this.landmarker) {
        // Created once and reused: each detector holds WASM and GPU memory,
        // and a new one per Start would leak it on every restart.
        say(this.status, "Loading the hand model…");
        this.landmarker = await createLandmarker();
      }

      say(this.status, "Asking for the camera…");
      this.camera = await startCamera(this.video);
      this.frameWidth = this.camera.width;
      this.frameHeight = this.camera.height;
      resizeOverlay(this.canvas, this.frameWidth, this.frameHeight);

      say(this.status, "Connecting…");
      this.socket = await PracticeSocket.connect(this.token, {
        onEval: (message, roundTrip) => this.onEval(message, roundTrip),
        onSuccess: (message) => this.mode?.onSuccess(message),
        onLetter: (message) => this.mode?.onLetter(message),
        onError: (error) => {
          if (error.code === "UNAUTHENTICATED") {
            this.teardown();
            this.onSessionEnded();
            return;
          }
          this.mode?.onError(errorText(error.code, error.detail));
        },
        onClose: () => {
          // Closing it ourselves (Stop) has already torn down; anything else
          // means the server went away while the camera was still running.
          if (!this.running) return;
          this.teardown();
          say(this.status, "Connection lost. Press Start camera to reconnect.", "fix");
        },
      });
      this.retarget();

      this.running = true;
      this.startButton.textContent = "Stop";
      this.startButton.disabled = false;
      say(this.status, `Live · ${this.frameWidth}×${this.frameHeight}`);
      requestAnimationFrame((time) => this.loop(time));
    } catch (error) {
      // Tear down first: teardown writes "Stopped.", which used to overwrite
      // the reason and leave the learner with no idea what went wrong.
      this.teardown();
      say(this.status, message(error), "fix");
      console.error(error);
      this.startButton.disabled = false;
    }
  }

  private loop(timestamp: number): void {
    if (!this.running || !this.camera || !this.landmarker) return;

    this.followResolution();

    const hand = detectHand(this.landmarker, this.camera.video, timestamp);
    if (hand) {
      this.onHand(hand, timestamp);
    } else {
      // No frame is sent, so the server's hold count stands. In free typing
      // the pause itself is the signal: the server reads it as the hand
      // letting go.
      clearOverlay(this.canvas);
      this.detected.textContent = "no hand in frame";
    }

    requestAnimationFrame((next) => this.loop(next));
  }

  /**
   * Re-send start when the camera's frame size changes -- a phone rotating,
   * another camera picked. Landmarks are normalized against the frame, so
   * frames sent under a stale size would be scaled wrongly (CLAUDE.md 7).
   */
  private followResolution(): void {
    const { videoWidth, videoHeight } = this.video;
    if (!videoWidth || !videoHeight) return;
    if (videoWidth === this.frameWidth && videoHeight === this.frameHeight) return;

    this.frameWidth = videoWidth;
    this.frameHeight = videoHeight;
    resizeOverlay(this.canvas, videoWidth, videoHeight);
    say(this.status, `Live · ${videoWidth}×${videoHeight}`);
    this.retarget();
  }

  private onHand(hand: DetectedHand, timestamp: number): void {
    drawHand(this.canvas, hand, this.mode?.overlay() ?? { hints: [], correct: false });
    this.socket?.sendFrame(hand);

    if (this.lastFrameAt) {
      // Smooth the camera rate so the number is readable rather than jittering.
      this.fps = this.fps * 0.9 + (1000 / (timestamp - this.lastFrameAt)) * 0.1;
    }
    this.lastFrameAt = timestamp;
  }

  private onEval(message: EvalMessage, roundTripMs: number): void {
    this.detected.textContent = `${targetName(message.pred)} · ${(message.confidence * 100).toFixed(0)}%`;
    this.stats.textContent = `camera ${this.fps.toFixed(0)} fps · server ${message.server_ms.toFixed(1)} ms · round trip ${roundTripMs} ms`;
    this.mode?.onEval(message);
  }

  private teardown(): void {
    this.running = false;
    this.socket?.close();
    this.camera?.stop();
    this.socket = null;
    this.camera = null;
    clearOverlay(this.canvas);
    this.startButton.textContent = "Start camera";
    say(this.status, "Stopped.");
  }
}

export function say(target: HTMLElement, text: string, tone: "good" | "fix" | "" = ""): void {
  target.textContent = text;
  target.className = tone;
}

/**
 * Show the reference drawing of a letter (public/signs/), or nothing when
 * there is none: a stub gesture, or a letter without a file.
 */
export function showSign(image: HTMLImageElement, symbol: string | null | undefined): void {
  if (!symbol || isDemoLabel(symbol)) {
    image.hidden = true;
    return;
  }
  image.onerror = () => (image.hidden = true);
  image.onload = () => (image.hidden = false);
  image.alt = `How to sign ${symbol}`;
  image.src = `/signs/${encodeURIComponent(symbol)}.png`;
}

/** Fill a hold meter: 0 to 1. */
export function fill(bar: HTMLElement, progress: number): void {
  bar.style.width = `${Math.round(progress * 100)}%`;
}

export function listHints(list: HTMLElement, items: string[]): void {
  list.replaceChildren(
    ...items.map((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }),
  );
}

export async function fetchLetters(): Promise<Letter[]> {
  const response = await fetch("/letters");
  if (!response.ok) throw new Error(`/letters returned ${response.status}`);
  return (await response.json()) as Letter[];
}

export function element<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`markup is missing #${id}`);
  return found as T;
}

export function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
