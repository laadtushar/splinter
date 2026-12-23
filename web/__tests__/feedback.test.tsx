import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { body, makeAuth, served, type AuthMock } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));

import { App } from "../components/App";

const fetchMock = vi.fn();
const TURN_ID = body("ask_reply").turn_id;

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test/");
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  auth = makeAuth(true);
});

async function withReply(reply: Response = served("ask_reply")) {
  fetchMock.mockResolvedValueOnce(reply);
  const user = userEvent.setup();
  render(<App />);
  await screen.findByLabelText("Your message");
  await user.type(screen.getByLabelText("Your message"), "hi there");
  await user.click(screen.getByRole("button", { name: "Send" }));
  await screen.findByText("Hello from the Twin");
  return user;
}

function feedbackBody(call: number) {
  return JSON.parse(fetchMock.mock.calls[call][1].body);
}

describe("thumbs under a Twin reply", () => {
  it("sends one thumb to /v1/feedback with the turn id and shows it pressed", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValueOnce(served("feedback_recorded"));
    const up = screen.getByRole("button", { name: "Good reply" });
    expect(up).toHaveAttribute("aria-pressed", "false");
    await user.click(up);
    expect(await screen.findByText("Thanks, saved.")).toBeInTheDocument();
    expect(fetchMock.mock.calls[1][0]).toBe("https://twin.example.test/v1/feedback");
    expect(fetchMock.mock.calls[1][1].headers.Authorization).toBe("Bearer tok-1");
    expect(feedbackBody(1)).toEqual({ turn_id: TURN_ID, thumb: "up" });
    expect(up).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("button", { name: "Wrong fact" })).not.toBeInTheDocument();
  });

  it("a down thumb offers three optional reasons; one tap replaces the thumb with a reason", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValue(served("feedback_recorded"));
    await user.click(screen.getByRole("button", { name: "Bad reply" }));
    const chips = await screen.findByRole("group", { name: /What was wrong/ });
    expect(within(chips).getAllByRole("button").map((b) => b.textContent)).toEqual(["Doesn’t sound like them", "Wrong fact", "Something\u2019s off"]);
    expect(feedbackBody(1)).toEqual({ turn_id: TURN_ID, thumb: "down" }); // no reason needed
    await user.click(within(chips).getByRole("button", { name: "Wrong fact" }));
    await screen.findByRole("button", { name: "Wrong fact", pressed: true });
    expect(feedbackBody(2)).toEqual({ turn_id: TURN_ID, thumb: "down", reason: "wrong_fact" });
    await user.click(screen.getByRole("button", { name: "Good reply" })); // changing the mind sends a replacement, no reason
    await screen.findByRole("button", { name: "Good reply", pressed: true });
    expect(feedbackBody(3)).toEqual({ turn_id: TURN_ID, thumb: "up" });
    expect(screen.queryByRole("group", { name: /What was wrong/ })).not.toBeInTheDocument();
  });

  it("a failed send says so, keeps the choice visible and retries on request", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValueOnce(served("error_upstream_unavailable")).mockResolvedValueOnce(served("feedback_recorded"));
    await user.click(screen.getByRole("button", { name: "Bad reply" }));
    expect(await screen.findByText(/feedback was not saved/)).toBeInTheDocument();
    expect(screen.queryByText("Thanks, saved.")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Thanks, saved.")).toBeInTheDocument();
    expect(screen.queryByText(/feedback was not saved/)).not.toBeInTheDocument();
    expect(feedbackBody(2)).toEqual({ turn_id: TURN_ID, thumb: "down" });
    expect(screen.getByRole("button", { name: "Bad reply" })).toHaveAttribute("aria-pressed", "true");
  });

  it("a network failure says so", async () => {
    const user = await withReply();
    fetchMock.mockRejectedValueOnce(new TypeError("failed"));
    await user.click(screen.getByRole("button", { name: "Good reply" }));
    expect(await screen.findByText(/Could not reach the chat, so your feedback was not saved/)).toBeInTheDocument();
  });

  it("a 403 grant_inactive, or any other 403, shows that access ended", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValueOnce(served("error_forbidden"));
    await user.click(screen.getByRole("button", { name: "Good reply" }));
    expect(await screen.findByRole("heading", { name: "Access ended" })).toBeInTheDocument();
  });

  it("a 401 signs the user out with a message", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValueOnce(served("error_unauthenticated"));
    await user.click(screen.getByRole("button", { name: "Good reply" }));
    expect(await screen.findByText(/session has ended/i)).toBeInTheDocument();
    expect(auth.signOut).toHaveBeenCalled();
  });

  it("a 404 or 422 says the reply can no longer be rated", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValueOnce(served("error_turn_not_found"));
    await user.click(screen.getByRole("button", { name: "Good reply" }));
    expect(await screen.findByText("This reply can no longer be rated.")).toBeInTheDocument();
  });

  it("a reply with no turn id (the pause line) has no thumbs", async () => {
    await withReply(served("ask_pause", { reply: "Hello from the Twin" }));
    expect(screen.queryByRole("group", { name: "Rate this reply" })).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("each reply is rated on its own turn id", async () => {
    const user = await withReply();
    fetchMock.mockResolvedValueOnce(served("ask_reply", { reply: "Second reply", turn_id: "t2" }));
    await user.type(screen.getByLabelText("Your message"), "again");
    await user.click(screen.getByRole("button", { name: "Send" }));
    await screen.findByText("Second reply");
    fetchMock.mockResolvedValueOnce(served("feedback_recorded"));
    await user.click(screen.getAllByRole("button", { name: "Good reply" })[1]);
    await screen.findByText("Thanks, saved.");
    expect(feedbackBody(2)).toEqual({ turn_id: "t2", thumb: "up" });
  });
});
