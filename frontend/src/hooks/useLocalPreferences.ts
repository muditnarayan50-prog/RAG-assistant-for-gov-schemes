import { useEffect, useState } from "react";
import type { Language } from "../types/answer";

const storageKey = "scheme-assistant.preferences.v1";

interface Preferences {
  language: Language;
  detail: "detailed";
}

function readPreferences(): Preferences {
  const fallback: Preferences = { language: "English", detail: "detailed" };
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(storageKey) ?? "null");
    if (value === null || typeof value !== "object") return fallback;
    const data = value as Record<string, unknown>;
    return {
      language: data.language === "Hindi" ? "Hindi" : "English",
      detail: "detailed",
    };
  } catch {
    return fallback;
  }
}

export function useLocalPreferences() {
  const [preferences, setPreferences] = useState<Preferences>(readPreferences);

  useEffect(() => {
    try {
      window.localStorage.setItem(storageKey, JSON.stringify(preferences));
    } catch {
      // Preferences are optional; the live workspace still works without storage.
    }
  }, [preferences]);

  return {
    ...preferences,
    setLanguage: (language: Language) => setPreferences((current) => ({ ...current, language })),
  };
}
