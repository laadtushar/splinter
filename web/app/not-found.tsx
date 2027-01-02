/** Next.js's own page is styled inline, which the policy refuses (`lib/security-headers.ts`). */
export default function NotFound() {
  return (
    <>
      <h1>Page not found</h1>
      <p><a href="/">Go to the first page</a></p>
    </>
  );
}
