import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { json, makeAuth, SESSION, type AuthMock } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));

import { ReviewApp } from "../components/ReviewApp";

const fetchMock = vi.fn();
const TURN = { turn_id: "t1", created_at: "2026-12-19T10:00:00+00:00", caller: "grantee", user_message: "kal milte hain?", reply: "haan pakka",
  guard_outcome: "ok", pair: "pending", done: false, rewrite_tag: null, picked: null };
const QUEUE = { turns: [TURN], leak_flags: [{ turn_id: "t1", index: 0, kind: "vault", record_ids: ["ab"], outcome: "dodged", created_at: "x" }], pairs: [] };
const VIGNETTE = { vignette: { id: "v1", scenario: "A scenario.", options: { a: "Option one", b: "Option two" } }, remaining: 2 };

function route(extra: Record<string, () => Response> = {}) {
  fetchMock.mockImplementation(async (url: string) => {
    const name = url.split("/v1/review/")[1];
    return (extra[name] ?? ({ queue: () => json(QUEUE), vignette: () => json(VIGNETTE) } as Record<string, () => Response>)[name] ?? (() => json({}, 404)))();
  });
}
const bodies = (name: string) => fetchMock.mock.calls.filter((c) => String(c[0]).endsWith(`/v1/review/${name}`)).map((c) => JSON.parse(c[1].body));

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test");
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  auth = makeAuth(true);
});

describe("the Owner's review page", () => {
  it("lists replies, flags (kind and outcome, no text) and the next vignette", async () => {
    route();
    render(<ReviewApp />);
    expect(await screen.findByRole("heading", { name: "Review queue" })).toBeInTheDocument();
    expect(screen.getByText("haan pakka")).toBeInTheDocument();
    expect(screen.getByText(/vault: dodged \(1 Record\)/)).toBeInTheDocument();
    expect(screen.getByText("A scenario.")).toBeInTheDocument();
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer tok-1");
  });

  it("sends a rewrite with its tag", async () => {
    route({ rewrite: () => json({ edit_distance: 4, edit_class: "light", record_id: null }) });
    const user = userEvent.setup();
    render(<ReviewApp />);
    const item = await screen.findByRole("listitem", { name: "Reply t1" });
    await user.type(within(item).getByLabelText("Your rewrite"), "haan zaroor");
    await user.selectOptions(within(item).getByLabelText("What kind of change?"), "fact");
    await user.click(within(item).getByRole("button", { name: "Save rewrite" }));
    expect(await screen.findByText("Rewrite saved.")).toBeInTheDocument();
    expect(bodies("rewrite")).toEqual([{ turn_id: "t1", text: "haan zaroor", tag: "fact" }]);
  });

  it("makes the pair on request, then picks by position", async () => {
    route({ pair: () => json({ turn_id: "t1", status: "ready", sampling_probability: 0.2, picked: null,
      candidates: [{ id: "c0", position: 0, text: "first text" }, { id: "c1", position: 1, text: "second text" }] }),
      pick: () => json({ recorded: true }) });
    const user = userEvent.setup();
    render(<ReviewApp />);
    await user.click(await screen.findByRole("button", { name: "Compare two replies" }));
    await user.click(await screen.findByRole("button", { name: /Pick 2: second text/ }));
    expect(bodies("pair")).toEqual([{ turn_id: "t1" }]);
    expect(bodies("pick")).toEqual([{ turn_id: "t1", position: 1 }]);
  });

  it("answers a vignette with an optional reason", async () => {
    route({ decision: () => json({ answered_at: "now" }) });
    const user = userEvent.setup();
    render(<ReviewApp />);
    await user.type(await screen.findByLabelText("Why? (optional)"), "friends first");
    await user.click(screen.getByRole("button", { name: /B: Option two/ }));
    expect(bodies("decision")).toEqual([{ vignette_id: "v1", choice: "b", reason: "friends first" }]);
  });

  it("says plainly when a pair cannot be made", async () => {
    route({ pair: () => json({ error: "budget_paused" }, 409) });
    const user = userEvent.setup();
    render(<ReviewApp />);
    await user.click(await screen.findByRole("button", { name: "Compare two replies" }));
    expect(await screen.findByText(/monthly budget is used up/)).toBeInTheDocument();
  });

  it("shows a Grantee's session that the page is not for it, and sends nothing", async () => {
    auth.getSession.mockResolvedValue({ data: { session: { ...SESSION, user: { id: "u2", app_metadata: { grant_id: "g1" } } } } });
    render(<ReviewApp />);
    expect(await screen.findByText("This page is for the Owner only.")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows the server's refusal when the Owner's page is forbidden or closed", async () => {
    route({ queue: () => json({ error: "review_closed" }, 403) });
    render(<ReviewApp />);
    expect(await screen.findByText(/opens once the test set is frozen/)).toBeInTheDocument();
  });

  it("offers no way to export, download or copy the queue's text", async () => {
    route();
    const { container } = render(<ReviewApp />);
    await screen.findByRole("heading", { name: "Review queue" });
    const controls = [...screen.queryAllByRole("button"), ...screen.queryAllByRole("link")].map((el) => (el.textContent ?? "") + " " + (el.getAttribute("aria-label") ?? ""));
    expect(controls.length).toBeGreaterThan(0); // not vacuous: the page has controls
    expect(controls.filter((t) => /export|download|copy|save as|csv|json/i.test(t))).toEqual([]);
    expect(container.querySelector("a[download], a[href^='blob:'], a[href^='data:']")).toBeNull();
  });

  it("shows sign-in when signed out", async () => {
    auth = makeAuth(false);
    render(<ReviewApp />);
    expect(await screen.findByLabelText("Email address")).toBeInTheDocument();
  });
});
