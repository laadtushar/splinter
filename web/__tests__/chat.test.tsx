import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { body, json, makeAuth, served, type AuthMock } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));

import { App } from "../components/App";

const fetchMock = vi.fn();
const NOTICE = body("ask_notice").notice;
const CONVERSATION = body("ask_notice").conversation_id;

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test/");
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  auth = makeAuth(true);
});

async function sendFirst(user: ReturnType<typeof userEvent.setup>, text = "hi there") {
  await screen.findByLabelText("Your message");
  await user.type(screen.getByLabelText("Your message"), text);
  await user.click(screen.getByRole("button", { name: "Send" }));
}

function lastBody(call = 0) {
  return JSON.parse(fetchMock.mock.calls[call][1].body);
}

describe("notice and agree flow", () => {
  it("shows the notice with no reply, then resends with agree and shows the reply", async () => {
    fetchMock.mockResolvedValueOnce(served("ask_notice")).mockResolvedValueOnce(served("ask_reply"));
    const user = userEvent.setup();
    render(<App />);
    await sendFirst(user);

    expect(await screen.findByText(NOTICE.text)).toBeInTheDocument();
    expect(screen.queryByText("Hello from the Twin")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Your message")).not.toBeInTheDocument();
    expect(fetchMock.mock.calls[0][0]).toBe("https://twin.example.test/v1/ask");
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer tok-1");
    expect(lastBody(0)).toEqual({ conversation_id: null, message: "hi there" });

    await user.click(screen.getByRole("button", { name: "I agree" }));
    expect(await screen.findByText("Hello from the Twin")).toBeInTheDocument();
    expect(lastBody(1)).toEqual({ conversation_id: CONVERSATION, message: "hi there", agree: true });
    expect(screen.queryByText(NOTICE.text)).not.toBeInTheDocument();
  });

  it("labels Twin messages as AI and shows the AI disclosure", async () => {
    fetchMock.mockResolvedValueOnce(served("ask_reply"));
    const user = userEvent.setup();
    render(<App />);
    await sendFirst(user);
    await screen.findByText("Hello from the Twin");
    expect(screen.getByText("AI")).toBeInTheDocument();
    expect(screen.getByText(/You are chatting with an AI/)).toBeInTheDocument();
  });

  it("keeps the notice up when agreeing fails, so it can be retried", async () => {
    fetchMock.mockResolvedValueOnce(served("ask_notice")).mockResolvedValueOnce(served("error_upstream_unavailable")).mockResolvedValueOnce(served("ask_reply"));
    const user = userEvent.setup();
    render(<App />);
    await sendFirst(user);
    await user.click(await screen.findByRole("button", { name: "I agree" }));
    expect(await screen.findByText(/temporarily unavailable/)).toBeInTheDocument();
    expect(screen.getByText(NOTICE.text)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "I agree" }));
    expect(await screen.findByText("Hello from the Twin")).toBeInTheDocument();
  });

  it("'Not now' sends nothing more and gives the message back", async () => {
    fetchMock.mockResolvedValueOnce(served("ask_notice"));
    const user = userEvent.setup();
    render(<App />);
    await sendFirst(user);
    await user.click(await screen.findByRole("button", { name: "Not now" }));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Your message")).toHaveValue("hi there");
  });
});

describe("error statuses", () => {
  async function failWith(res: Response) {
    fetchMock.mockResolvedValueOnce(res);
    const user = userEvent.setup();
    render(<App />);
    await sendFirst(user, "my question");
    return user;
  }

  it("403 grant_inactive shows that access ended", async () => {
    await failWith(served("error_grant_inactive"));
    expect(await screen.findByRole("heading", { name: "Access ended" })).toBeInTheDocument();
    expect(screen.getByText("Your access to this chat has ended.")).toBeInTheDocument();
  });

  it("a plain 403 (a token minted after revocation) also shows that access ended", async () => {
    await failWith(served("error_forbidden"));
    expect(await screen.findByRole("heading", { name: "Access ended" })).toBeInTheDocument();
  });

  it("403 friend_chat_closed says the chat is not open yet and keeps the message", async () => {
    await failWith(served("error_friend_chat_closed"));
    expect(await screen.findByText(/not open yet/)).toBeInTheDocument();
    expect(screen.getByLabelText("Your message")).toHaveValue("my question");
  });

  it("429 asks to slow down, honours Retry-After and disables Send meanwhile", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const user = await failWith(served("error_rate_limited", {}, { "Retry-After": "7" }));
      expect(await screen.findByText(/too quickly.*7 seconds/)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
      expect(user).toBeTruthy();
      await vi.advanceTimersByTimeAsync(7100);
      await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeEnabled());
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([502, 503])("%i says to try again and keeps the message", async (status) => {
    await failWith(json({ error: "x" }, status, status === 503 ? { "Retry-After": "5" } : {}));
    expect(await screen.findByText(/temporarily unavailable.*try again/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Your message")).toHaveValue("my question");
  });

  it("a network failure says so", async () => {
    fetchMock.mockRejectedValueOnce(new TypeError("failed"));
    const user = userEvent.setup();
    render(<App />);
    await sendFirst(user);
    expect(await screen.findByText(/Could not reach the chat/)).toBeInTheDocument();
  });

  it("401 signs the user out with a message", async () => {
    await failWith(served("error_unauthenticated"));
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
    expect(auth.signOut).toHaveBeenCalled();
    expect(screen.getByText(/session has ended/)).toBeInTheDocument();
  });
});

describe("withdraw", () => {
  it("explains what is and is not erased, and does nothing until confirmed", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Withdraw" }));
    const dialog = screen.getByRole("alertdialog");
    expect(dialog).toHaveTextContent(/chats with the Twin and any feedback/);
    expect(dialog).toHaveTextContent(/backups may hold them for up to 30 days/);
    expect(dialog).toHaveTextContent(/Owner.s own Records.*not.*erased/s);
    expect(dialog).toHaveTextContent(/Counts and times are kept, and so is the record that you agreed and left/);
    expect(dialog).toHaveTextContent(/name and sign-in email are deleted by hand within 7 days/);
    expect(dialog).toHaveTextContent(/correction the Owner wrote to their own Records after reading a chat is not erased/);
    expect(dialog).not.toHaveTextContent(/Only counts/);
    expect(fetchMock).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("posts /v1/withdraw with the bearer, signs out and shows a confirmation", async () => {
    fetchMock.mockResolvedValueOnce(served("withdrawn"));
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Withdraw" }));
    await user.click(screen.getByRole("button", { name: /Yes, withdraw/ }));
    expect(await screen.findByRole("heading", { name: "You have withdrawn" })).toBeInTheDocument();
    expect(fetchMock.mock.calls[0][0]).toBe("https://twin.example.test/v1/withdraw");
    expect(fetchMock.mock.calls[0][1].method).toBe("POST");
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer tok-1");
    expect(auth.signOut).toHaveBeenCalled();
  });

  it("stays signed in and says so when withdrawal fails", async () => {
    fetchMock.mockResolvedValueOnce(served("error_upstream_unavailable"));
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Withdraw" }));
    await user.click(screen.getByRole("button", { name: /Yes, withdraw/ }));
    expect(await screen.findByText(/temporarily unavailable/)).toBeInTheDocument();
    expect(auth.signOut).not.toHaveBeenCalled();
  });
});

describe("sign out", () => {
  it("signs out and shows the sign-in page", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Sign out" }));
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
    expect(auth.signOut).toHaveBeenCalled();
  });
});
