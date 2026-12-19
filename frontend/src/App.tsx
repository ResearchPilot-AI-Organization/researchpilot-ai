import { useEffect, useState } from "react";
import { Shell } from "./components/Shell";
import { LabProvider } from "./lab";
import { EvaluationPage } from "./pages/Evaluation";
import { EvidenceExplorer } from "./pages/EvidenceExplorer";
import { Landing } from "./pages/Landing";
import { Observatory } from "./pages/Observatory";
import { ReviewPage } from "./pages/Review";
import { Studio } from "./pages/Studio";
import { VerificationPage } from "./pages/Verification";

const read = () => location.hash.replace(/^#\/?/, "").split("/") as [string, string?];

export function App() {
  const [[page, id], setPage] = useState(read);
  useEffect(() => {
    const onHash = () => { setPage(read()); window.scrollTo(0, 0); };
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, []);
  return (
    <LabProvider>
      {!page ? <Landing /> : (
        <Shell page={page} id={id}>
          {page === "observatory" ? <Observatory id={id} /> : page === "evidence" ? <EvidenceExplorer paperId={id} />
            : page === "verification" ? <VerificationPage id={id} /> : page === "review" ? <ReviewPage id={id} />
            : page === "evaluation" ? <EvaluationPage /> : <Studio id={id} />}
        </Shell>
      )}
    </LabProvider>
  );
}
