/**
 * Learn mode: pick a letter, show it, get corrected finger by finger.
 *
 * Holds the panel's DOM and nothing with a lifetime; the camera and socket are
 * the stage's (stage.ts).
 */

import { demoExtendedFingers, hintText, targetName } from "../i18n";
import type { EvalMessage, Hint, SessionTarget } from "../ws-client";
import { element, fill, listHints, say, showSign, type Letter, type Mode, type Stage } from "./stage";

/** How long a passed letter stays on screen before the next one. */
const ADVANCE_MS = 900;

export class LearnMode implements Mode {
  private readonly targetSelect = element<HTMLSelectElement>("target");
  private readonly feedback = element<HTMLElement>("feedback");
  private readonly detail = element<HTMLElement>("target-detail");
  private readonly holdBar = element<HTMLElement>("hold-bar");
  private readonly hintList = element<HTMLElement>("hints");
  private readonly sign = element<HTMLImageElement>("sign-learn");

  private hints: Hint[] = [];
  private correct = false;
  /** The delayed move to the next letter after a success, if one is pending. */
  private pendingAdvance: number | null = null;

  constructor(
    private readonly stage: Stage,
    private readonly letters: Letter[],
  ) {
    this.targetSelect.replaceChildren(
      ...letters.map((letter) => {
        const option = document.createElement("option");
        option.value = String(letter.id);
        option.textContent = targetName(letter.symbol);
        return option;
      }),
    );
    this.targetSelect.addEventListener("change", () => {
      // A manual choice wins over an automatic advance still waiting to fire.
      this.cancelPendingAdvance();
      this.retarget();
    });
    this.drawTargetHint();
  }

  get target(): SessionTarget | null {
    const letter = this.letter;
    return letter ? { mode: "learn", letterId: letter.id } : null;
  }

  enter(): void {}

  /** A pending advance belongs to this tab only. */
  leave(): void {
    this.cancelPendingAdvance();
  }

  overlay(): { hints: Hint[]; correct: boolean } {
    return { hints: this.hints, correct: this.correct };
  }

  onEval(message: EvalMessage): void {
    this.hints = message.hints;
    this.correct = message.correct;
    fill(this.holdBar, message.hold_progress);

    if (message.correct) {
      say(this.feedback, "Hold it…", "good");
      listHints(this.hintList, []);
      return;
    }
    say(this.feedback, `Show: ${targetName(this.letter?.symbol ?? "")}`);
    listHints(
      this.hintList,
      message.hints.map((hint) => hintText(hint.finger, hint.code)),
    );
  }

  onSuccess(): void {
    say(this.feedback, "Correct.", "good");
    listHints(this.hintList, []);

    // Let the learner see the result before the target changes. The selection
    // moves only when the server is told, so the two never disagree.
    this.cancelPendingAdvance();
    this.pendingAdvance = window.setTimeout(() => {
      this.pendingAdvance = null;
      const index = this.letters.findIndex((letter) => letter.id === this.letter?.id);
      const next = this.letters[(index + 1) % this.letters.length];
      if (!next) return;
      this.targetSelect.value = String(next.id);
      this.retarget();
    }, ADVANCE_MS);
  }

  onLetter(): void {
    // Only free typing types letters.
  }

  onError(text: string): void {
    say(this.feedback, text, "fix");
  }

  private get letter(): Letter | undefined {
    const id = Number(this.targetSelect.value);
    return this.letters.find((letter) => letter.id === id);
  }

  private retarget(): void {
    this.drawTargetHint();
    this.hints = [];
    this.correct = false;
    fill(this.holdBar, 0);
    say(this.feedback, `Show: ${targetName(this.letter?.symbol ?? "")}`);
    this.stage.retarget();
  }

  private drawTargetHint(): void {
    const symbol = this.letter?.symbol ?? "";
    showSign(this.sign, symbol);
    const extended = demoExtendedFingers(symbol);
    const names = ["thumb", "index", "middle", "ring", "little"];
    this.detail.textContent = extended
      ? `extend: ${names.filter((_, index) => extended[index]).join(", ") || "nothing"}`
      : symbol;
  }

  private cancelPendingAdvance(): void {
    if (this.pendingAdvance !== null) window.clearTimeout(this.pendingAdvance);
    this.pendingAdvance = null;
  }
}
