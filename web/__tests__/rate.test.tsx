import { readFileSync } from "node:fs";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { body, json, makeAuth, served, SESSION, tokenSession, type AuthMock } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));
const redirect = vi.fn();
vi.mock("next/navigation", () => ({ redirect: (to: string) => redirect(to) }));

import { App } from "../components/App";
import { RateApp } from "../components/RateApp";

const RATER = tokenSession({ grant_id: "g", grant_kind: "grantee" });
const STRANGER = tokenSession({ grant_id: "s", grant_kind: "stranger" });
const fetchMock = vi.fn();
const TEXTS = { prompt: "dinner?", left: "haan chalo", right: "maybe later" };
const trial = (item: object = {}, extra: object = {}) => served("rating_item_trial", { total: 3, ...extra, item: { ...TEXTS, ...item } });
const pool = () => served("rating_item_pool", {
  total: 3, item: { id: "g0-p001", prompt: "best season?", options: [{ option_id: "o1", text: "rain" }, { option_id: "o2", text: "winter" }] },
});
const done = (total: number) => served("rating_done", { done: total, total });
const NOTICE = body("rating_notice").notice;

function answer(...replies: Response[]) {
  replies.forEach((r) => fetchMock.mockResolvedValueOnce(r));
}
const sent = (n: number) => [String(fetchMock.mock.calls[n][0]).split("/v1/")[1], JSON.parse(fetchMock.mock.calls[n][1].body)];
const save = () => screen.getByRole("button", { name: "Save and continue" });

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test");
  fetchMock.mockReset();
  redirect.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  auth = makeAuth(true);
  auth.getSession.mockResolvedValue({ data: { session: RATER } });
});

describe("the rating page", () => {
  it("asks the two registered covariate questions first and needs both", async () => {
    answer(served("rating_covariates"), trial());
    render(<RateApp />);
    expect(await screen.findByRole("group", { name: "How often do you text with the Owner?" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "How familiar are you with AI chat assistants (ChatGPT, Claude...)?" })).toBeInTheDocument();
    const start = screen.getByRole("button", { name: "Start" });
    await userEvent.click(screen.getByLabelText("4. Once/twice a week"));
    expect(start).toBeDisabled();
    await userEvent.click(screen.getByLabelText("6. Use them frequently in my workflow"));
    await userEvent.click(start);
    await screen.findByText("dinner?");
    expect(sent(1)).toEqual(["rating/covariates", { texting_frequency: 4, ai_familiarity: 6 }]);
  });

  it("saves a trial only with a choice and a confidence, and says nothing about right or wrong", async () => {
    answer(trial(), done(3));
    const { container } = render(<RateApp />);
    expect(await screen.findByRole("group", { name: "Which is the real reply?" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: /Left.*haan chalo/s }));
    expect(save()).toBeDisabled();
    await userEvent.click(screen.getByRole("radio", { name: "4" }));
    await userEvent.click(save());
    expect(await screen.findByText(/All done/)).toBeInTheDocument();
    expect(sent(1)).toEqual(["rating/answer", { id: "g0-t001", choice: "left", confidence: 4 }]);
    expect(container.textContent).not.toMatch(/correct|wrong|score/i);
  });

  it("asks whether a topic text was seen before only once the choice is saved, then the closing question", async () => {
    const seen = served("rating_seen", { done: 1, total: 1, item: { id: "g0-t001", ...TEXTS } });
    answer(trial({ question: "writing" }), seen, served("rating_closing", { done: 1, total: 1 }), done(1));
    render(<RateApp />);
    await screen.findByRole("group", { name: "Which one did the Owner write?" });
    expect(screen.queryByText(/had you seen/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: /Left/ }));
    await userEvent.click(screen.getByRole("radio", { name: "3" }));
    await userEvent.click(save());
    expect(await screen.findByRole("group", { name: "Before today, had you seen either of these two texts?" })).toBeInTheDocument();
    expect(screen.getByText("Your choice is saved. One question about the same two texts.")).toHaveFocus();
    expect(screen.getByText("haan chalo")).toBeInTheDocument();
    expect(screen.getAllByRole("radio").every((r) => !(r as HTMLInputElement).checked)).toBe(true);
    expect(save()).toBeDisabled();
    await userEvent.click(screen.getByRole("radio", { name: "Not sure" }));
    await userEvent.click(save());
    expect(await screen.findByRole("group", { name: /did you look up this study/ })).toBeInTheDocument();
    expect(save()).toBeDisabled(); // the last answer is not carried over
    await userEvent.click(screen.getByRole("radio", { name: "No" }));
    expect(save()).toBeDisabled(); // a Grantee answers both
    await userEvent.click(screen.getByRole("radio", { name: "A few times" }));
    await userEvent.click(save());
    expect(await screen.findByText(/All done/)).toBeInTheDocument();
    expect(sent(2)).toEqual(["rating/seen", { id: "g0-t001", seen: "unsure" }]);
    expect(sent(3)).toEqual(["rating/closing", { looked_up: false, remembered: "few" }]);
  });

  it("asks a Grantee both closing questions, saved with one submit", async () => {
    answer(served("rating_closing", { done: 1, total: 1 }), done(1));
    render(<RateApp />);
    const remembered = await screen.findByRole("group", { name: "Some of the messages were from your own chats. When you chose, how often did you remember the real reply?" });
    expect(screen.getByText("Two last questions. Your answers count either way.")).toHaveFocus();
    expect([...remembered.querySelectorAll("label")].map((l) => l.textContent)).toEqual(["Never", "A few times", "About half the time", "Most of the time"]);
    await userEvent.click(screen.getByRole("radio", { name: "Most of the time" }));
    expect(save()).toBeDisabled();
    await userEvent.click(screen.getByRole("radio", { name: "Yes" }));
    await userEvent.click(save());
    await screen.findByText(/All done/);
    expect(sent(1)).toEqual(["rating/closing", { looked_up: true, remembered: "most" }]);
  });

  it("asks a stranger only whether they looked the study up", async () => {
    auth.getSession.mockResolvedValue({ data: { session: STRANGER } });
    answer(served("rating_closing", { done: 1, total: 1 }), done(1));
    render(<RateApp />);
    await screen.findByRole("group", { name: /did you look up this study/ });
    expect(screen.queryByRole("group", { name: /remember the real reply/ })).not.toBeInTheDocument();
    expect(screen.getByText("One last question. Your answers count either way.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: "No" }));
    await userEvent.click(save());
    await screen.findByText(/All done/);
    expect(sent(1)).toEqual(["rating/closing", { looked_up: false }]);
  });

  it("says that rating has closed as soon as the page is opened after the release", async () => {
    answer(served("rating_closed"));
    render(<RateApp />);
    expect(await screen.findByText("Rating has closed. Thank you.")).toHaveFocus();
    expect(screen.queryByRole("button", { name: "Save and continue" })).not.toBeInTheDocument();
  });

  it("ranks a pool by tapping every reply in order", async () => {
    answer(pool(), done(1));
    render(<RateApp />);
    await userEvent.click(await screen.findByRole("button", { name: /winter/ }));
    expect(save()).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: /rain/ }));
    await userEvent.click(save());
    await screen.findByText(/All done/);
    expect(sent(1)).toEqual(["rating/answer", { id: "g0-p001", ranking: ["o2", "o1"] }]);
  });

  it("asks the style question and pauses before each later session", async () => {
    answer(trial({ session: 2, question: "style" }), trial({ id: "g0-t002", session: 3 }));
    render(<RateApp />);
    expect(await screen.findByText(/Session 1 of 4 is done/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Start session 2 of 4" }));
    expect(screen.getByRole("group", { name: "Which sounds more like the Owner?" })).toBeInTheDocument();
    expect(screen.getByText("1 of 3 · session 2 of 4")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("radio", { name: /Left/ }));
    await userEvent.click(screen.getByRole("radio", { name: "1" }));
    await userEvent.click(save());
    expect(await screen.findByText(/Session 2 of 4 is done/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start session 3 of 4" })).toBeInTheDocument();
  });

  it("does not pause a session already started, and asks who wrote a topic text", async () => {
    answer(trial({ session: 4, question: "writing" }, { session_started: true }));
    render(<RateApp />);
    expect(await screen.findByRole("group", { name: "Which one did the Owner write?" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Start session/ })).not.toBeInTheDocument();
  });

  it("says that rating has closed, and shows no item again", async () => {
    answer(trial(), served("error_rating_closed"));
    render(<RateApp />);
    await userEvent.click(await screen.findByRole("radio", { name: /Right/ }));
    await userEvent.click(screen.getByRole("radio", { name: "2" }));
    await userEvent.click(save());
    expect(await screen.findByText("Rating has closed. Thank you.")).toHaveFocus();
    expect(screen.queryByRole("button", { name: "Save and continue" })).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2); // nothing is loaded again
  });

  it("keeps the choice when the save does not get through, and reloads after a conflict", async () => {
    answer(trial());
    fetchMock.mockRejectedValueOnce(new Error("offline"));
    answer(served("error_already_rated"), trial({ id: "g0-t002", prompt: "next one" }));
    render(<RateApp />);
    await userEvent.click(await screen.findByRole("radio", { name: /Right/ }));
    await userEvent.click(screen.getByRole("radio", { name: "2" }));
    await userEvent.click(save());
    expect(await screen.findByText(/Could not reach the server/)).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Right/ })).toBeChecked();
    await userEvent.click(save());
    expect(await screen.findByText("next one")).toBeInTheDocument();
    expect(screen.getByText(/already answered/)).toBeInTheDocument();
  });

  it("gives up on a request that never gets an answer, and points a Grantee to the chat page to withdraw", async () => {
    answer(trial());
    render(<RateApp />);
    await screen.findByText("dinner?");
    expect(fetchMock.mock.calls[0][1].signal).toBeInstanceOf(AbortSignal);
    expect(screen.getByRole("link", { name: /Withdraw/ })).toHaveAttribute("href", "/");
    expect(screen.queryByRole("button", { name: "Withdraw" })).not.toBeInTheDocument();
  });

  it("asks a signed-out visitor to sign in and calls nothing but the wake-up", async () => {
    auth.getSession.mockResolvedValue({ data: { session: null } });
    render(<RateApp />);
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
    expect(fetchMock.mock.calls.filter(([url]) => url !== "https://twin.example.test/healthz")).toEqual([]);
  });

  it("is not for the Owner", async () => {
    auth.getSession.mockResolvedValue({ data: { session: SESSION } });
    render(<RateApp />);
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("invited raters only"));
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows a stranger the rating notice first and sends the agreement to that version", async () => {
    auth.getSession.mockResolvedValue({ data: { session: STRANGER } });
    answer(served("rating_notice"), trial());
    render(<RateApp />);
    expect(await screen.findByLabelText("Notice text")).toHaveTextContent(NOTICE.text.replace(/\s+/g, " "));
    expect(screen.queryByText("dinner?")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "I agree" }));
    await screen.findByText("dinner?");
    expect(sent(1)).toEqual(["rating/agree", { version: NOTICE.version }]);
  });

  it("lets a stranger withdraw after a confirm step", async () => {
    auth.getSession.mockResolvedValue({ data: { session: STRANGER } });
    answer(trial(), served("withdrawn"));
    render(<RateApp />);
    await userEvent.click(await screen.findByRole("button", { name: "Withdraw" }));
    await userEvent.click(screen.getByRole("button", { name: "Yes, withdraw and erase my answers" }));
    expect(await screen.findByRole("heading", { name: "You have withdrawn" })).toBeInTheDocument();
    expect(String(fetchMock.mock.calls[1][0])).toMatch(/\/v1\/withdraw$/);
    expect(auth.signOut).toHaveBeenCalled();
  });

  it("sends a rating-only user from the chat to the rating page and shows no chat", async () => {
    auth.getSession.mockResolvedValue({ data: { session: STRANGER } });
    render(<App />);
    await waitFor(() => expect(redirect).toHaveBeenCalledWith("/rate"));
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("does not load again over a save when the token is refreshed", async () => {
    answer(trial());
    render(<RateApp />);
    await screen.findByText("dinner?");
    const refreshed = tokenSession({ grant_id: "g", grant_kind: "grantee", n: 2 });
    await act(async () => auth.onAuthStateChange.mock.calls[0][0]("TOKEN_REFRESHED", refreshed));
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it.each([["the first load", [json({}, 401)]], ["a save", [trial(), json({}, 401)]]])(
    "brings back the sign-in form when %s is refused as signed out", async (_name, replies) => {
      answer(...replies);
      render(<RateApp />);
      if (replies.length > 1) {
        await userEvent.click(await screen.findByRole("radio", { name: /Left/ }));
        await userEvent.click(screen.getByRole("radio", { name: "1" }));
        await userEvent.click(save());
      }
      expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
      expect(screen.getByText(/session has ended/)).toBeInTheDocument();
      expect(auth.signOut).toHaveBeenCalledWith({ scope: "local" });
    });

  it("moves focus to each new screen and around the withdraw step", async () => {
    auth.getSession.mockResolvedValue({ data: { session: STRANGER } });
    answer(served("rating_covariates"), trial(), trial({ id: "g0-t002", session: 2 }));
    render(<RateApp />);
    await waitFor(() => expect(screen.getByText("Two questions before you start.")).toHaveFocus());
    await userEvent.click(screen.getByLabelText("1. Never"));
    await userEvent.click(screen.getByLabelText("1. Never used or heard of them"));
    await userEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() => expect(screen.getByRole("group", { name: "Message" })).toHaveFocus());
    await userEvent.click(screen.getByRole("radio", { name: /Left/ }));
    await userEvent.click(screen.getByRole("radio", { name: "1" }));
    await userEvent.click(save());
    await waitFor(() => expect(screen.getByText(/Session 1 of 4 is done/)).toHaveFocus());
    await userEvent.click(screen.getByRole("button", { name: "Withdraw" }));
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveFocus();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: "Withdraw" })).toHaveFocus();
  });

  it("lays out each line of a message or reply in its own direction", () => {
    expect(readFileSync("app/globals.css", "utf8")).toMatch(/\.notice, \.text \{[^}]*unicode-bidi: plaintext/);
  });
});

describe("the rating page with a keyboard or a screen reader", () => {
  it("describes the message with the progress, and says each reply's rank", async () => {
    answer(pool());
    render(<RateApp />);
    const message = await screen.findByRole("group", { name: "Message" });
    expect(message).toHaveAccessibleDescription("1 of 3 · session 1 of 4 best season?");
    await userEvent.click(screen.getByRole("button", { name: /Not ranked:\s*winter/ }));
    expect(screen.getByRole("button", { name: /Rank 1:\s*winter/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("gives the pressed button its focus back and announces the same failure again", async () => {
    answer(trial());
    render(<RateApp />);
    await userEvent.click(await screen.findByRole("radio", { name: /Left/ }));
    await userEvent.click(screen.getByRole("radio", { name: "1" }));
    for (let i = 0; i < 2; i++) {
      let fail!: () => void;
      fetchMock.mockReturnValueOnce(new Promise((_, reject) => { fail = () => reject(new Error("offline")); }));
      await userEvent.click(save());
      expect(screen.getByRole("alert")).toBeEmptyDOMElement();
      save().blur(); // as a browser does to a button that becomes disabled; jsdom does not
      await act(async () => fail());
      expect(screen.getByRole("alert")).toHaveTextContent("Could not reach the server");
      expect(save()).toHaveFocus();
    }
  });

  it("keeps the page heading when the first load fails", async () => {
    fetchMock.mockRejectedValueOnce(new Error("offline"));
    render(<RateApp />);
    expect(await screen.findByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Rating" })).toBeInTheDocument();
  });

  it("describes the withdraw warning and closes it on Escape", async () => {
    auth.getSession.mockResolvedValue({ data: { session: STRANGER } });
    answer(trial());
    render(<RateApp />);
    await userEvent.click(await screen.findByRole("button", { name: "Withdraw" }));
    expect(screen.getByRole("alertdialog")).toHaveAccessibleDescription(/your answers are erased.*name and sign-in email are deleted by hand within 7 days/);
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Withdraw" })).toHaveFocus();
  });

  it("moves focus to the sign-in heading when the session ends, then to the code field", async () => {
    answer(json({}, 401));
    render(<RateApp />);
    const heading = await screen.findByRole("heading", { name: "Sign in" });
    expect(heading).toHaveFocus();
    await userEvent.type(screen.getByLabelText("Email address"), "rater@example.com");
    await userEvent.click(screen.getByRole("button", { name: "Send me a code" }));
    expect(await screen.findByLabelText("6-digit code")).toHaveFocus();
  });
});
