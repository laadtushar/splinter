import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { makeAuth, type AuthMock } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));

import { App } from "../components/App";

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test");
  auth = makeAuth(false);
});

async function requestCode(user: ReturnType<typeof userEvent.setup>) {
  await user.type(await screen.findByLabelText("Email address"), "friend@example.com");
  await user.click(screen.getByRole("button", { name: "Send me a code" }));
}

describe("sign-in", () => {
  it("never creates a user, then verifies the 6-digit code", async () => {
    const user = userEvent.setup();
    render(<App />);
    await requestCode(user);
    expect(auth.signInWithOtp).toHaveBeenCalledWith({ email: "friend@example.com", options: { shouldCreateUser: false } });
    await user.type(await screen.findByLabelText("6-digit code"), "123456");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(auth.verifyOtp).toHaveBeenCalledWith({ email: "friend@example.com", token: "123456", type: "email" });
  });

  it("gives the same answer when the email is not invited (the send fails)", async () => {
    const user = userEvent.setup();
    const ok = render(<App />);
    await requestCode(user);
    const invitedText = (await screen.findByText(/If this email address has been invited/)).textContent;
    ok.unmount();

    auth = makeAuth(false);
    auth.signInWithOtp.mockResolvedValue({ data: {}, error: { message: "Signups not allowed for otp", status: 422 } });
    render(<App />);
    await requestCode(user);
    const unknownText = (await screen.findByText(/If this email address has been invited/)).textContent;
    expect(unknownText).toBe(invitedText);
    expect(screen.queryByText(/not allowed|not invited|unknown/i)).not.toBeInTheDocument();
  });

  it("shows a plain, announced error for a wrong code", async () => {
    auth.verifyOtp.mockResolvedValue({ data: {}, error: { message: "Token has expired or is invalid" } });
    const user = userEvent.setup();
    render(<App />);
    await requestCode(user);
    await user.type(await screen.findByLabelText("6-digit code"), "000000");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    const alert = await screen.findByText(/That code did not work/);
    expect(alert.closest("[role=alert]")).not.toBeNull();
    expect(screen.queryByText(/expired or is invalid/)).not.toBeInTheDocument();
  });

  it("labels its inputs", async () => {
    render(<App />);
    expect(await screen.findByLabelText("Email address")).toHaveAttribute("type", "email");
  });
});
