import type { Metadata } from "next";
import { RateApp } from "../../components/RateApp";

export const metadata: Metadata = { title: "Rate replies", description: "A private research study: rate replies." };

export default function Page() {
  return <RateApp />;
}
