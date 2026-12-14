import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [
      {
        source: "/proof",
        destination: "/proof.html",
      },
    ];
  },
};

export default nextConfig;
