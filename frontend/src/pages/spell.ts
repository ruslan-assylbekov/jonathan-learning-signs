/**
 * Spell a word: the letters of a word, one target after another.
 *
 * Each letter is an ordinary target (`start` with mode "spell"), so the server
 * holds, hints and records attempts exactly as in Learn; this tab only walks
 * the word. Letters the model cannot recognise yet -- the dynamic ones -- are
 * filled in for the learner and marked as such, never claimed as signed.
 */

import { hintText, targetName } from "../i18n";
import type { EvalMessage, Hint, SessionTarget } from "../ws-client";
import { element, fill, listHints, say, showSign, type Letter, type Mode, type Stage } from "./stage";

/** Everyday words written with the static letters only (docs/alphabet.md). */
const WORDS = [
  "МАМА",
  "ПАПА",
  "КОТ",
  "МИР",
  "СОК",
  "ЛЕС",
  "НОС",
  "ЛУНА",
  "РЫБА",
  "МУХА",
  "НЕБО",
  "ФОТО",
  "ЭХО",
  "ЖУК",
  "УТРО",
  "СЛОН",
  "ХЛЕБ",
  "КНИГА",
  "ШКОЛА",
  "ВЕЧЕР",
  "МОЛОКО",
  "ЯБЛОКО",
  "ПРИВЕТ",
  "СПАСИБО",
];

const ADVANCE_MS = 700;
const NEXT_WORD_MS = 2000;

type Slot = { symbol: string; letter: Letter | undefined; state: "todo" | "done" | "skipped" };

export class SpellMode implements Mode {
  private readonly wordSelect = element<HTMLSelectElement>("word");
  private readonly custom = element<HTMLFormElement>("custom-word");
  private readonly customInput = element<HTMLInputElement>("custom-word-input");
  private readonly boxes = element<HTMLElement>("word-letters");
  private readonly feedback = element<HTMLElement>("spell-feedback");
  private readonly holdBar = element<HTMLElement>("spell-hold-bar");
  private readonly hintList = element<HTMLElement>("spell-hints");
  private readonly note = element<HTMLElement>("spell-note");
  private readonly sign = element<HTMLImageElement>("sign-spell");

  private readonly bySymbol: Map<string, Letter>;
  private slots: Slot[] = [];
  private index = 0;
  private hints: Hint[] = [];
  private correct = false;
  private pending: number | null = null;

  constructor(
    private readonly stage: Stage,
    letters: Letter[],
  ) {
    this.bySymbol = new Map(letters.map((letter) => [letter.symbol, letter]));
    this.wordSelect.replaceChildren(
      ...WORDS.map((word) => {
        const option = document.createElement("option");
        option.value = option.textContent = word;
        return option;
      }),
    );
    this.wordSelect.addEventListener("change", () => this.load(this.wordSelect.value));
    this.custom.addEventListener("submit", (event) => {
      event.preventDefault();
      const word = this.customInput.value;
      this.customInput.value = "";
      this.customInput.blur();
      this.load(word);
    });
    this.load(WORDS[0] ?? "");
  }

  get target(): SessionTarget | null {
    const letter = this.slots[this.index]?.letter;
    return letter ? { mode: "spell", letterId: letter.id } : null;
  }

  enter(): void {}

  leave(): void {
    this.cancelPending();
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
    this.prompt();
    listHints(
      this.hintList,
      message.hints.map((hint) => hintText(hint.finger, hint.code)),
    );
  }

  onSuccess(): void {
    const slot = this.slots[this.index];
    if (!slot) return;
    slot.state = "done";
    this.draw();
    say(this.feedback, `${targetName(slot.symbol)} ✓`, "good");
    listHints(this.hintList, []);
    this.cancelPending();
    this.pending = window.setTimeout(() => {
      this.pending = null;
      this.advance(this.index + 1);
    }, ADVANCE_MS);
  }

  onLetter(): void {
    // Only free typing types letters.
  }

  onError(text: string): void {
    say(this.feedback, text, "fix");
  }

  /** Start a word. Anything that is not a Cyrillic letter is dropped. */
  private load(raw: string): void {
    this.cancelPending();
    const symbols = [...raw.toUpperCase()].filter((char) => /[А-ЯЁ]/.test(char));
    this.slots = symbols.map((symbol) => {
      const letter = this.bySymbol.get(symbol);
      return { symbol, letter, state: letter ? "todo" : "skipped" };
    });

    const skipped = [...new Set(this.slots.filter((s) => !s.letter).map((s) => s.symbol))];
    say(
      this.note,
      skipped.length
        ? `Not recognised from the camera yet, filled in for you: ${skipped.join(" ")}`
        : "",
    );
    if (WORDS.includes(symbols.join(""))) this.wordSelect.value = symbols.join("");

    if (!this.slots.some((slot) => slot.letter)) {
      this.index = this.slots.length;
      this.draw();
      this.showCurrentSign();
      say(this.feedback, symbols.length ? "No letter here can be signed yet." : "Type a word.");
      this.stage.retarget();
      return;
    }
    this.advance(0);
  }

  /** Move to the first signable letter from `from` on, or finish the word. */
  private advance(from: number): void {
    let index = from;
    while (index < this.slots.length && !this.slots[index]?.letter) index++;
    this.index = index;
    this.hints = [];
    this.correct = false;
    fill(this.holdBar, 0);
    listHints(this.hintList, []);
    this.draw();
    this.showCurrentSign();

    if (index >= this.slots.length) {
      say(this.feedback, "Word done!", "good");
      this.stage.retarget(); // no target: the session stops until the next word
      this.pending = window.setTimeout(() => {
        this.pending = null;
        const next = WORDS[(WORDS.indexOf(this.wordSelect.value) + 1) % WORDS.length];
        if (next) this.load(next);
      }, NEXT_WORD_MS);
      return;
    }
    this.prompt();
    this.stage.retarget();
  }

  private prompt(): void {
    const slot = this.slots[this.index];
    if (slot) say(this.feedback, `Show: ${targetName(slot.symbol)}`);
  }

  /** The drawing follows the letter being signed; none once the word is done. */
  private showCurrentSign(): void {
    showSign(this.sign, this.slots[this.index]?.letter ? this.slots[this.index]?.symbol : null);
  }

  private draw(): void {
    this.boxes.replaceChildren(
      ...this.slots.map((slot, index) => {
        const box = document.createElement("span");
        box.textContent = slot.symbol;
        box.className = index === this.index ? "current" : slot.state === "todo" ? "" : slot.state;
        if (slot.state === "skipped") box.title = "Not recognised from the camera yet";
        return box;
      }),
    );
  }

  private cancelPending(): void {
    if (this.pending !== null) window.clearTimeout(this.pending);
    this.pending = null;
  }
}
