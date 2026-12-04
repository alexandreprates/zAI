// The "New match" form of the Live screen: each side is a built-in bot or a trained model
// (`GET /api/models`), the map is the stage a model was trained on, plus the count overrides,
// seed and auto restart. Submitting creates the match (`POST /api/matches`).

import { createMatch } from "../api";
import type { Agent, MatchInfo, ModelInfo } from "../types";
import { h } from "../ui/dom";

const POLICY = "policy:";

export interface NewMatchForm {
  el: HTMLFormElement;
  /** Trained models to offer (keeps the current choices). */
  setModels(models: readonly ModelInfo[]): void;
}

/** The request body of a new match (pure; `models` resolves a stage to its env config). */
export function matchRequest(
  values: {
    human: string;
    zombies: string;
    stage: string;
    deterministic: boolean;
    autoRestart: boolean;
    zombieCount: string;
    foodCount: string;
    seed: string;
  },
  models: readonly ModelInfo[],
): Record<string, unknown> {
  const agent = (v: string): Agent => (v.startsWith(POLICY) ? { policy: v.slice(POLICY.length) } : (v as Agent));
  const model = (v: string): ModelInfo | undefined =>
    v.startsWith(POLICY) ? models.find((m) => m.id === v.slice(POLICY.length)) : undefined;
  // A stage is the full env config of a training run (preferably the selected model's, so
  // its zombie count carries over); count fields override it.
  const picked = [model(values.zombies), model(values.human)].find((m) => m !== undefined && m.stage === values.stage);
  const base = (picked ?? models.find((m) => m.stage === values.stage && values.stage !== ""))?.config ?? {};
  const config: Record<string, unknown> = { ...base };
  if (values.zombieCount !== "") config.zombie_count = Number(values.zombieCount);
  if (values.foodCount !== "") config.food_count = Number(values.foodCount);
  return {
    human: agent(values.human),
    zombies: agent(values.zombies),
    deterministic: values.deterministic,
    auto_restart: values.autoRestart,
    config,
    ...(values.seed !== "" ? { seed: Number(values.seed) } : {}),
  };
}

export function createNewMatchForm(onCreated: (match: MatchInfo) => void): NewMatchForm {
  let models: readonly ModelInfo[] = [];

  const agentSelect = (name: string): HTMLSelectElement =>
    h("select", { class: "select", name }, new Option("scripted", "scripted"), new Option("random", "random"));
  const human = agentSelect("human");
  const zombies = agentSelect("zombies");
  const stage = h("select", { class: "select", name: "stage" }, new Option("server default", ""));
  const note = h("p", { class: "form-note", hidden: true });
  const deterministic = h("input", { type: "checkbox", name: "deterministic" });
  const autoRestart = h("input", { type: "checkbox", name: "auto_restart" });
  autoRestart.checked = true;
  const zombieCount = h("input", { class: "input", type: "number", name: "zombie_count", min: "1", max: "64", placeholder: "default" });
  const foodCount = h("input", { class: "input", type: "number", name: "food_count", min: "0", max: "128", placeholder: "default" });
  const seed = h("input", { class: "input", type: "number", name: "seed", min: "0", placeholder: "random" });
  const submit = h("button", { class: "btn primary", type: "submit" }, "Start");
  const error = h("p", { class: "form-error", role: "alert", hidden: true });
  const row = (label: string, control: HTMLElement): HTMLLabelElement =>
    h("label", { class: "form-row" }, h("span", { class: "field-label", text: label }), control);
  const el = h(
    "form",
    { class: "new-match" },
    row("Human", human),
    row("Zombies", zombies),
    row("Map", stage),
    note,
    h("label", { class: "check" }, deterministic, "Deterministic policies"),
    row("Zombie count", zombieCount),
    row("Food count", foodCount),
    row("Seed", seed),
    h("label", { class: "check" }, autoRestart, "Auto restart"),
    submit,
    error,
  );

  const selected = (select: HTMLSelectElement): ModelInfo | undefined =>
    select.value.startsWith(POLICY) ? models.find((m) => m.id === select.value.slice(POLICY.length)) : undefined;

  /** Warns when a trained model plays on a map other than the one it was trained on. */
  function updateNote(): void {
    const off = [selected(human), selected(zombies)].filter((m): m is ModelInfo => m !== undefined && m.stage !== stage.value);
    note.hidden = off.length === 0;
    note.textContent = off.map((m) => `${m.id} was trained on ${m.stage}`).join("; ");
  }

  /** Picking a trained model switches the map to its training stage (zombies take priority). */
  function onAgentChange(): void {
    const m = selected(zombies) ?? selected(human);
    if (m) stage.value = m.stage;
    updateNote();
  }
  human.addEventListener("change", onAgentChange);
  zombies.addEventListener("change", onAgentChange);
  stage.addEventListener("change", updateNote);

  el.addEventListener("submit", (ev) => {
    ev.preventDefault();
    error.hidden = true;
    submit.disabled = true;
    const body = matchRequest(
      {
        human: human.value,
        zombies: zombies.value,
        stage: stage.value,
        deterministic: deterministic.checked,
        autoRestart: autoRestart.checked,
        zombieCount: zombieCount.value,
        foodCount: foodCount.value,
        seed: seed.value,
      },
      models,
    );
    createMatch(body)
      .then(onCreated)
      .catch((e: Error) => {
        error.textContent = e.message;
        error.hidden = false;
      })
      .finally(() => (submit.disabled = false));
  });

  return {
    el,
    setModels(next: readonly ModelInfo[]): void {
      models = next;
      for (const [select, side] of [
        [human, "human"],
        [zombies, "zombie"],
      ] as const) {
        const current = select.value;
        select.querySelector("optgroup")?.remove();
        const own = models.filter((m) => m.side === side);
        if (own.length > 0) {
          const group = h("optgroup", { label: "trained" });
          for (const m of own) group.append(new Option(`${m.id} · it ${m.iteration} · ${m.stage}`, POLICY + m.id));
          select.append(group);
        }
        select.value = [...select.options].some((o) => o.value === current) ? current : "scripted";
      }
      const current = stage.value;
      stage.replaceChildren(new Option("server default", ""));
      for (const s of [...new Set(models.map((m) => m.stage))].sort()) stage.append(new Option(s, s));
      stage.value = [...stage.options].some((o) => o.value === current) ? current : "";
      updateNote();
    },
  };
}
