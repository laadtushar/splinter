import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { body, json, makeAuth, served, type AuthMock, tokenSession } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));

import { ReviewApp } from "../components/ReviewApp";

const fetchMock = vi.fn();
const TURN = body("review_queue").turns[0];
const VIGNETTE = body("review_vignette").vignette;

function route(extra: Record<string, () => Response> = {}) {
  fetchMock.mockImplementation(async (url: string) => {
    const name = url.split("/v1/review/")[1];
    return (extra[name] ?? ({ queue: () => served("review_queue"), vignette: () => served("review_vignette") } as Record<string, () => Response>)[name] ?? (() => json({}, 404)))();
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
    expect(screen.getByText(TURN.reply)).toBeInTheDocument();
    expect(screen.getByText(/vault: dodged \(1 Record\)/)).toBeInTheDocument();
    expect(screen.getByText(VIGNETTE.scenario)).toBeInTheDocument();
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer tok-1");
  });

  it("sends a rewrite with its tag", async () => {
    route({ rewrite: () => served("review_rewrite") });
    const user = userEvent.setup();
    render(<ReviewApp />);
    const item = await screen.findByRole("listitem", { name: `Reply ${TURN.turn_id}` });
    await user.type(within(item).getByLabelText("Your rewrite"), "haan zaroor");
    await user.selectOptions(within(item).getByLabelText("What kind of change?"), "fact");
    await user.click(within(item).getByRole("button", { name: "Save rewrite" }));
    expect(await screen.findByText("Rewrite saved.")).toBeInTheDocument();
    expect(bodies("rewrite")).toEqual([{ turn_id: TURN.turn_id, text: "haan zaroor", tag: "fact" }]);
  });

  it("makes the pair on request, then picks by position", async () => {
    route({ pair: () => served("review_pair"), pick: () => served("review_pick") });
    const user = userEvent.setup();
    render(<ReviewApp />);
    await user.click(await screen.findByRole("button", { name: "Compare two replies" }));
    await user.click(await screen.findByRole("button", { name: /Pick 2: haan, kal pakka/ }));
    expect(bodies("pair")).toEqual([{ turn_id: TURN.turn_id }]);
    expect(bodies("pick")).toEqual([{ turn_id: TURN.turn_id, position: 1 }]);
  });

  it("answers a vignette with an optional reason", async () => {
    route({ decision: () => served("review_decision") });
    const user = userEvent.setup();
    render(<ReviewApp />);
    await user.type(await screen.findByLabelText("Why? (optional)"), "friends first");
    await user.click(screen.getByRole("button", { name: /B: Watch the race/ }));
    expect(bodies("decision")).toEqual([{ vignette_id: VIGNETTE.id, choice: "b", reason: "friends first" }]);
  });

  it("says plainly when a pair cannot be made", async () => {
    route({ pair: () => served("error_budget_paused") });
    const user = userEvent.setup();
    render(<ReviewApp />);
    await user.click(await screen.findByRole("button", { name: "Compare two replies" }));
    expect(await screen.findByText(/monthly budget is used up/)).toBeInTheDocument();
  });

  it("shows a Grantee's session that the page is not for it, and sends nothing", async () => {
    auth.getSession.mockResolvedValue({ data: { session: tokenSession({ grant_id: "g1" }) } });
    render(<ReviewApp />);
    expect(await screen.findByText("This page is for the Owner only.")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows the server's refusal when the Owner's page is forbidden or closed", async () => {
    route({ queue: () => served("error_review_closed") });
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
