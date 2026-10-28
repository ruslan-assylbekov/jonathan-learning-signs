/**
 * Free typing: sign letters, they appear as text.
 *
 * The server decides when a held letter counts as typed (domain typing.py) and
 * sends it as a `letter` message; this tab only edits the text. Space, delete
 * and the letters the model cannot recognise yet are buttons and keys.
 */

import { isDemoLabel, targetName } from "../i18n";
import type { EvalMessage, Hint, LetterMessage, SessionTarget } from "../ws-client";
import { element, fill, say, type Letter, type Mode } from "./stage";

/** The RSL dactyl alphabet (docs/alphabet.md), in order. */
const ALPHABET = [..."АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"];

export class TypeMode implements Mode {
  private readonly output = element<HTMLElement>("typed");
  private readonly candidate = element<HTMLElement>("type-candidate");
  private readonly holdBar = element<HTMLElement>("type-hold-bar");
  private readonly extra = element<HTMLElement>("type-extra");
  private readonly copyButton = element<HTMLButtonElement>("type-copy");

  private text = "";
  private counting = false;
  private active = false;

  readonly target: SessionTarget = { mode: "type" };

  constructor(letters: Letter[]) {
    // Letters the camera cannot produce yet -- the dynamic ones -- are offered
    // as keys, so any word can still be written.
    const recognised = new Set(letters.map((letter) => letter.symbol));
    this.extra.replaceChildren(
      ...ALPHABET.filter((symbol) => !recognised.has(symbol)).map((symbol) =>
        this.key(symbol, () => this.append(symbol)),
      ),
    );

    element<HTMLButtonElement>("type-space").addEventListener("click", () => this.append(" "));
    element<HTMLButtonElement>("type-backspace").addEventListener("click", () => this.erase());
    element<HTMLButtonElement>("type-clear").addEventListener("click", () => this.render(""));
    this.copyButton.addEventListener("click", () => void this.copy());

    document.addEventListener("keydown", (event) => this.onKey(event));
    this.render("");
  }

  enter(): void {
    this.active = true;
  }

  leave(): void {
    this.active = false;
    this.counting = false;
    fill(this.holdBar, 0);
  }

  overlay(): { hints: Hint[]; correct: boolean } {
    return { hints: [], correct: this.counting };
  }

  onEval(message: EvalMessage): void {
    this.counting = message.correct;
    fill(this.holdBar, message.hold_progress);
    this.candidate.textContent = message.correct ? targetName(message.pred) : "–";
  }

  onLetter(message: LetterMessage): void {
    // Stub labels are gestures, not letters: typed as their names, bracketed,
    // so the text never pretends a gesture was a letter.
    this.append(isDemoLabel(message.symbol) ? `[${targetName(message.symbol)}]` : message.symbol);
  }

  onSuccess(): void {
    // Typing has no target to succeed at.
  }

  onError(text: string): void {
    say(this.candidate, text, "fix");
  }

  private onKey(event: KeyboardEvent): void {
    if (!this.active || event.ctrlKey || event.metaKey || event.altKey) return;
    // Leave keys alone while the learner is typing into a field or on a button
    // that Space would press.
    const focus = document.activeElement;
    if (focus instanceof HTMLInputElement || focus instanceof HTMLTextAreaElement) return;
    if (event.key === " " && focus instanceof HTMLButtonElement) return;

    if (event.key === " ") {
      event.preventDefault();
      this.append(" ");
    } else if (event.key === "Backspace") {
      event.preventDefault();
      this.erase();
    }
  }

  private append(text: string): void {
    this.render(this.text + text);
  }

  private erase(): void {
    // By code point, so a bracketed stub label goes whole and a Cyrillic
    // letter is never split.
    const bracket = this.text.endsWith("]") ? this.text.lastIndexOf("[") : -1;
    this.render(bracket >= 0 ? this.text.slice(0, bracket) : [...this.text].slice(0, -1).join(""));
  }

  private render(text: string): void {
    this.text = text;
    this.output.textContent = text;
    this.copyButton.disabled = text.length === 0;
  }

  private async copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(this.text);
      this.copyButton.textContent = "Copied";
    } catch {
      this.copyButton.textContent = "Copy failed";
    }
    window.setTimeout(() => (this.copyButton.textContent = "Copy"), 1200);
  }

  private key(label: string, onPress: () => void): HTMLButtonElement {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", onPress);
    return button;
  }
}
