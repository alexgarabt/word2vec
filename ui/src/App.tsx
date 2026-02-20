import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import { TrainPage } from "./pages/TrainPage.tsx";
import { ExplorePage } from "./pages/ExplorePage.tsx";
import { useTraining, TrainingProvider } from "./hooks/use-training.tsx";
import { cn } from "./lib/utils.ts";

function NavBar() {
    const { state } = useTraining();
    const canExplore = state.status === "done";

    return (
        <nav className="border-b border-border bg-card px-6 py-3 flex items-center gap-6">
            <h1 className="text-lg font-bold tracking-tight text-accent">
                Word2Vec Explorer
            </h1>
            <div className="flex gap-1">
                <NavLink
                    to="/"
                    className={({ isActive }) =>
                        cn(
                            "px-3 py-1.5 rounded-md text-sm font-medium transition-colors",
                            isActive
                                ? "bg-accent text-accent-foreground"
                                : "text-muted-foreground hover:text-foreground hover:bg-muted",
                        )
                    }
                >
                    Train
                </NavLink>
                <NavLink
                    to="/explore"
                    className={({ isActive }) =>
                        cn(
                            "px-3 py-1.5 rounded-md text-sm font-medium transition-colors",
                            !canExplore && "opacity-40 pointer-events-none",
                            isActive
                                ? "bg-accent text-accent-foreground"
                                : "text-muted-foreground hover:text-foreground hover:bg-muted",
                        )
                    }
                >
                    Explore
                </NavLink>
            </div>
        </nav>
    );
}

export function App() {
    return (
        <BrowserRouter>
            <TrainingProvider>
                <div className="min-h-screen flex flex-col bg-background text-foreground">
                    <NavBar />
                    <main className="flex-1">
                        <Routes>
                            <Route path="/" element={<TrainPage />} />
                            <Route path="/explore" element={<ExplorePage />} />
                        </Routes>
                    </main>
                </div>
            </TrainingProvider>
        </BrowserRouter>
    );
}
