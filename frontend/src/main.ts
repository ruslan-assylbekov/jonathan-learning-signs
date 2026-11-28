import "./style.css";
import { AuthError, register, savedSession, signIn, signOut, type Session } from "./auth";
import { isDemoLabel } from "./i18n";
import { LearnMode } from "./pages/learn";
import { SpellMode } from "./pages/spell";
import { fetchLetters, message, type Mode, Stage } from "./pages/stage";
import { TypeMode } from "./pages/type";

const authForm = byId<HTMLFormElement>("auth");
const app = byId<HTMLElement>("app");
const account = byId<HTMLElement>("account");

function showApp(session: Session): void {
  authForm.hidden = true;
  app.hidden = false;
  account.hidden = false;
  byId<HTMLElement>("account-email").textContent = session.email;
  void startModes(session);
}

async function startModes(session: Session): Promise<void> {
  const stage = new Stage(session.token, () =>
    showSignIn("Your session ended. Please sign in again."),
  );

  let letters;
  try {
    letters = await fetchLetters();
  } catch (error) {
    byId<HTMLElement>("status").textContent = `Backend unreachable: ${message(error)}`;
    return;
  }
  // Say plainly that these are not sign language yet, so a screenshot of this
  // screen can never be mistaken for a working RSL recogniser.
  byId<HTMLElement>("banner").hidden = !letters.some((letter) => isDemoLabel(letter.symbol));

  const modes: Record<string, Mode> = {
    learn: new LearnMode(stage, letters),
    spell: new SpellMode(stage, letters),
    type: new TypeMode(letters),
  };
  const tabs = [...document.querySelectorAll<HTMLButtonElement>(".tab")];
  let current: Mode | null = null;

  const open = (name: string): void => {
    const mode = modes[name];
    if (!mode || mode === current) return;
    current?.leave();
    for (const tab of tabs) {
      const selected = tab.dataset.mode === name;
      tab.setAttribute("aria-selected", String(selected));
      byId<HTMLElement>(`panel-${tab.dataset.mode}`).hidden = !selected;
    }
    current = mode;
    mode.enter();
    // The socket follows the tab: the server now works for this mode.
    stage.use(mode);
  };
  for (const tab of tabs) tab.addEventListener("click", () => open(tab.dataset.mode ?? ""));
  setupSignToggle();

  open("learn");
  stage.enable();
}

const SIGNS_HIDDEN_KEY = "signs-hidden";

/** The "Hide pictures" button; the choice is remembered in this browser. */
function setupSignToggle(): void {
  const button = byId<HTMLButtonElement>("toggle-signs");
  const apply = (hidden: boolean): void => {
    document.body.classList.toggle("signs-off", hidden);
    button.textContent = hidden ? "Show pictures" : "Hide pictures";
    button.setAttribute("aria-pressed", String(hidden));
  };

  let hidden = false;
  try {
    hidden = localStorage.getItem(SIGNS_HIDDEN_KEY) === "1";
  } catch {
    // Storage can be blocked (private window); the button still works.
  }
  apply(hidden);

  button.addEventListener("click", () => {
    hidden = !hidden;
    apply(hidden);
    try {
      localStorage.setItem(SIGNS_HIDDEN_KEY, hidden ? "1" : "0");
    } catch {
      // Not remembered this time; nothing else depends on it.
    }
  });
}

function showSignIn(reason = ""): void {
  signOut();
  // A fresh page is the simplest way to drop the camera, socket and render
  // loop of the session that just ended.
  if (!app.hidden) {
    location.reload();
    return;
  }
  app.hidden = true;
  account.hidden = true;
  authForm.hidden = false;
  byId<HTMLElement>("auth-error").textContent = reason;
  byId<HTMLElement>("status").textContent = "";
}

async function submit(action: typeof signIn): Promise<void> {
  const email = byId<HTMLInputElement>("auth-email").value.trim();
  const password = byId<HTMLInputElement>("auth-password").value;
  const error = byId<HTMLElement>("auth-error");
  error.textContent = "";
  try {
    showApp(await action(email, password));
  } catch (cause) {
    error.textContent = cause instanceof AuthError ? cause.message : String(cause);
  }
}

authForm.addEventListener("submit", (event) => {
  event.preventDefault();
  void submit(signIn);
});
byId<HTMLButtonElement>("register").addEventListener("click", () => {
  if (authForm.reportValidity()) void submit(register);
});
byId<HTMLButtonElement>("sign-out").addEventListener("click", () => showSignIn());

const session = savedSession();
if (session) showApp(session);
else showSignIn();

function byId<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`markup is missing #${id}`);
  return found as T;
}
