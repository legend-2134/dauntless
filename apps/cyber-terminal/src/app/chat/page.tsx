import type { Metadata } from "next";
import { DauntlessExperience } from "@/components/dauntless/DauntlessExperience";

export const metadata: Metadata = {
  title: "Dauntless Chat",
  description:
    "Chat with Dauntless-35B and generate images with RealVisXL on the boot-attested node. Hold $DAUNTLESS to unlock.",
};

/** Served at https://dauntless.rip/chat through the site repo's rewrite; opens the holder chat directly. */
export default function ChatPage() {
  return <DauntlessExperience startWithTerminalOpen />;
}
