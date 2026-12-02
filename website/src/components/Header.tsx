import { Github, Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";

interface HeaderLinkProps {
  href: string;
  children: React.ReactNode;
  external?: boolean;
}

const HeaderLink = ({ href, children, external }: HeaderLinkProps) => {
  return (
    <a
      href={href}
      target={external ? "_blank" : undefined}
      rel={external ? "noopener noreferrer" : undefined}
      className="inline-flex min-h-11 items-center whitespace-nowrap px-1 text-xs font-medium text-muted-foreground transition-colors sm:text-sm hover:text-primary"
    >
      {children}
    </a>
  );
};

const Header = () => {
  const [isDark, setIsDark] = useState(() => {
    // Check if dark mode is already set, default to light mode (false)
    try { return localStorage.getItem("benchy-theme") === "dark"; } catch { return false; }
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", isDark);
    try { localStorage.setItem("benchy-theme", isDark ? "dark" : "light"); } catch { /* storage unavailable */ }
  }, [isDark]);

  const toggleTheme = () => {
    setIsDark(dark => !dark);
  };

  return (
    <header className="sticky top-0 z-50 px-2 pt-2 sm:px-6 sm:pt-4">
      <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-1 rounded-full bg-background/80 px-2 sm:px-6 backdrop-blur-md border border-border/50 shadow-lg shadow-black/5 dark:shadow-black/20">
        <a href="/" className="shrink-0 pl-1 font-mono text-lg font-semibold sm:text-2xl tracking-tight text-foreground">
          benchy
        </a>
        <nav className="flex shrink-0 items-center gap-0.5 sm:gap-6">
          <HeaderLink href="https://arxiv.org/abs/2609.30550" external>Paper</HeaderLink>
          <HeaderLink href="https://latamboard.ai" external>LatamBoard</HeaderLink>
          <a
            href="https://github.com/surus-lat/benchy"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex h-11 w-11 items-center justify-center text-sm text-muted-foreground transition-colors hover:text-primary"
            aria-label="GitHub repository"
          >
            <Github className="h-5 w-5" />
          </a>
          <button
            onClick={toggleTheme}
            className="inline-flex h-11 w-11 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            aria-label="Toggle theme"
            aria-pressed={isDark}
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </nav>
      </div>
    </header>
  );
};

export default Header;
