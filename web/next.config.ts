import type { NextConfig } from "next";
import { connectOrigins, SECURITY_HEADERS } from "./lib/security-headers";

connectOrigins(); // a malformed address stops the build here, not every page later

const nextConfig: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  productionBrowserSourceMaps: false,
  headers: async () => [{ source: "/:path*", headers: SECURITY_HEADERS }],
};

export default nextConfig;
