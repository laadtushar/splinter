import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { readConfig } from "./config";

let client: SupabaseClient | undefined;

/** The browser client, one per page. Holds only the publishable key. The session stays in localStorage: the pages have no
 *  server code, and a cookie would send the sign-in tokens to the web host with every page request. */
export function getSupabase(): SupabaseClient {
  const config = readConfig();
  if (!config) throw new Error("missing public configuration");
  client ??= createClient(config.supabaseUrl, config.supabaseKey);
  return client;
}
