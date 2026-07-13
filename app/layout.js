export const metadata = {
  title: "Midcraft - Champion Pool Optimizer",
  description: "Find a resilient midlane champion pool using patch-specific matchup data.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
