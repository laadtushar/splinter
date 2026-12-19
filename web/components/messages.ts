import type { ApiError } from "../lib/twin-api";

/** Plain wording for each failure. None of it says whether an email is invited. */
export function messageFor(error: ApiError): string {
  switch (error.code) {
    case "grant_inactive":
      return "Your access to this chat has ended.";
    case "friend_chat_closed":
      return "The chat is not open yet. Please come back later.";
    case "rate_limited":
      return `You are sending messages too quickly. Please wait ${error.retryAfterSeconds} seconds and try again.`;
    case "unauthenticated":
      return "Your session has ended. Please sign in again.";
    case "not_found":
      return "That conversation could not be found. Start a new one.";
    case "invalid":
      return "That message could not be sent. Check it and try again.";
    case "network":
      return "Could not reach the chat. Check your connection and try again.";
    case "forbidden":
      return "You cannot use this chat with this account.";
    case "unavailable":
      return "The chat is temporarily unavailable. Please try again in a moment.";
  }
}

/** Wording for a thumb that did not save. The 401 and 403 cases are handled by the chat itself. */
export function feedbackMessageFor(error: ApiError): string {
  switch (error.code) {
    case "rate_limited":
      return `You are going too fast. Please wait ${error.retryAfterSeconds} seconds and try again.`;
    case "network":
      return "Could not reach the chat, so your feedback was not saved.";
    case "not_found":
    case "invalid":
      return "This reply can no longer be rated.";
    default:
      return "Your feedback was not saved. Please try again.";
  }
}
