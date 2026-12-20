import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { json, makeAuth, SESSION, type AuthMock } from "./helpers";

let auth: AuthMock;
vi.mock("../lib/supabase", () => ({ getSupabase: () => ({ auth }) }));

import { GrantsApp } from "../components/GrantsApp";

const fetchMock = vi.fn();
const PAT = { grant_id: "g1", display_name: "Pat", status: "active", created_at: "2026-12-01T10:00:00+00:00", revoked_at: null, facet_ids: ["general", "work"] };
const OLD = { grant_id: "g2", display_name: "Olly", status: "revoked", created_at: "2026-11-01T10:00:00+00:00", revoked_at: "2026-12-05T10:00:00+00:00", facet_ids: ["general"] };
const LIST = { grants: [PAT, OLD], available_facets: ["general", "work", "family"] };

function route(extra: Record<string, () => Response> = {}) {
  fetchMock.mockImplementation(async (url: string) => {
    const name = url.split("/v1/grants/")[1];
    return (extra[name] ?? ({ list: () => json(LIST) } as Record<string, () => Response>)[name] ?? (() => json({}, 404)))();
  });
}
const bodies = (name: string) => fetchMock.mock.calls.filter((c) => String(c[0]).endsWith(`/v1/grants/${name}`)).map((c) => JSON.parse(c[1].body));
const patItem = () => screen.findByRole("listitem", { name: "Grant Pat" });

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test");
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  auth = makeAuth(true);
});

describe("the Owner's Grant page", () => {
  it("lists the Grants with status and Facets, and offers no export or download", async () => {
    route();
    const { container } = render(<GrantsApp />);
    expect(await screen.findByRole("heading", { name: "Grants" })).toBeInTheDocument();
    const pat = within(await patItem());
    expect(pat.getByText(/Pat · active/)).toBeInTheDocument();
    expect(pat.getByLabelText("general")).toBeChecked();
    expect(pat.getByLabelText("work")).toBeChecked();
    expect(pat.getByLabelText("family")).not.toBeChecked();
    const olly = within(screen.getByRole("listitem", { name: "Grant Olly" }));
    expect(olly.getByText(/Olly · revoked/)).toBeInTheDocument();
    expect(olly.queryByRole("button")).toBeNull(); // a revoked Grant has nothing to press
    expect(olly.getByLabelText("general")).toBeDisabled();
    expect(screen.queryByText(/export|download/i)).toBeNull();
    expect(container.querySelector("a[download]")).toBeNull();
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer tok-1");
    expect(bodies("list")).toEqual([{}]);
  });

  it("saves the checked Facets", async () => {
    route({ facets: () => json({ grant_id: "g1", facet_ids: ["general"] }) });
    const user = userEvent.setup();
    render(<GrantsApp />);
    const pat = within(await patItem());
    expect(pat.getByRole("button", { name: "Save" })).toBeDisabled(); // nothing changed yet
    await user.click(pat.getByLabelText("work"));
    await user.click(pat.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Saved.")).toBeInTheDocument();
    expect(bodies("facets")).toEqual([{ grant_id: "g1", facet_ids: ["general"] }]);
  });

  it("can widen a Grant back to a Facet it does not hold", async () => {
    route({ facets: () => json({ grant_id: "g1", facet_ids: ["general", "work", "family"] }) });
    const user = userEvent.setup();
    render(<GrantsApp />);
    const pat = within(await patItem());
    await user.click(pat.getByLabelText("family"));
    await user.click(pat.getByRole("button", { name: "Save" }));
    expect(bodies("facets")).toEqual([{ grant_id: "g1", facet_ids: ["general", "work", "family"] }]);
  });

  it("will not save an empty set, and says why", async () => {
    route();
    const user = userEvent.setup();
    render(<GrantsApp />);
    const pat = within(await patItem());
    await user.click(pat.getByLabelText("general"));
    await user.click(pat.getByLabelText("work"));
    expect(pat.getByRole("button", { name: "Save" })).toBeDisabled();
    expect(pat.getByText(/at least one Facet/)).toBeInTheDocument();
    expect(bodies("facets")).toEqual([]);
  });

  it("asks before revoking, and sends nothing until confirmed", async () => {
    route({ revoke: () => json({ revoked: true, grant_id: "g1" }) });
    const user = userEvent.setup();
    render(<GrantsApp />);
    const pat = within(await patItem());
    await user.click(pat.getByRole("button", { name: "Revoke" }));
    expect(pat.getByText(/Revoke Pat's access now\?/)).toBeInTheDocument();
    expect(bodies("revoke")).toEqual([]);
    await user.click(pat.getByRole("button", { name: "Cancel" }));
    expect(pat.queryByText(/access now\?/)).toBeNull();
    expect(bodies("revoke")).toEqual([]);
    await user.click(pat.getByRole("button", { name: "Revoke" }));
    await user.click(pat.getByRole("button", { name: "Yes, revoke" }));
    expect(await screen.findByText("Revoked.")).toBeInTheDocument();
    expect(bodies("revoke")).toEqual([{ grant_id: "g1" }]);
  });

  it("shows the server's refusal in words", async () => {
    route({ facets: () => json({ error: "vault_facet" }, 422) });
    const user = userEvent.setup();
    render(<GrantsApp />);
    const pat = within(await patItem());
    await user.click(pat.getByLabelText("work"));
    await user.click(pat.getByRole("button", { name: "Save" }));
    expect(await screen.findByText("The Vault can never be shared.")).toBeInTheDocument();
  });

  it("shows a Grantee's session that the page is not for it, and sends nothing", async () => {
    auth.getSession.mockResolvedValue({ data: { session: { ...SESSION, user: { id: "u2", app_metadata: { grant_id: "g1" } } } } });
    render(<GrantsApp />);
    expect(await screen.findByText("This page is for the Owner only.")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows the server's 403 as the Owner-only message", async () => {
    route({ list: () => json({ error: "forbidden" }, 403) });
    render(<GrantsApp />);
    expect(await screen.findByText("This page is for the Owner only.")).toBeInTheDocument();
  });

  it("shows sign-in when signed out", async () => {
    auth = makeAuth(false);
    render(<GrantsApp />);
    expect(await screen.findByLabelText("Email address")).toBeInTheDocument();
  });
});
