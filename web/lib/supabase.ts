import { createBrowserClient } from "@supabase/ssr";
import type { SupabaseClient } from "@supabase/supabase-js";
import { readConfig } from "./config";

/** The browser client (a singleton inside @supabase/ssr). Holds only the publishable key. */
export function getSupabase(): SupabaseClient {
  const config = readConfig();
  if (!config) throw new Error("missing public configuration");
  return createBrowserClient(config.supabaseUrl, config.supabaseKey);
}
