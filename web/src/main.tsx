import { openLink, wsUrl } from "@horilab/web";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { backend } from "./actions";
import { App } from "./App";
import { useScreen } from "./store";
import "./index.css";

const { apply, setLink } = useScreen.getState();
openLink(wsUrl("/api/ws", window.location), { message: apply, state: setLink });

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <App actions={backend} />
    </StrictMode>,
  );
}
