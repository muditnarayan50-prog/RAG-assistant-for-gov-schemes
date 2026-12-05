export function formatProvider(provider: "local" | "groq"): string {
  return provider === "local" ? "Local Ollama" : "Groq cloud";
}

export function formatScore(score: number): string {
  return Number.isFinite(score) ? score.toFixed(3) : "Not available";
}

export function formatLocation(level: string | null, state: string | null): string {
  return state ?? level ?? "Location not specified";
}

export function safeExternalUrl(value: string): string | undefined {
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:"
      ? url.href
      : undefined;
  } catch {
    return undefined;
  }
}
