// Next.js inlines NEXT_PUBLIC_* only when they are read as literal `process.env.NEXT_PUBLIC_X`,
// so each is read by name here. All three are public by design.
export type Config = { supabaseUrl: string; supabaseKey: string; twinApiUrl: string };

export function readConfig(): Config | null {
  const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL ?? "";
  const supabaseKey = process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ?? "";
  const twinApiUrl = (process.env.NEXT_PUBLIC_TWIN_API_URL ?? "").replace(/\/+$/, "");
  if (!supabaseUrl || !supabaseKey || !twinApiUrl) return null;
  return { supabaseUrl, supabaseKey, twinApiUrl };
}
