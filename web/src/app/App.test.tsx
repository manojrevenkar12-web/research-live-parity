import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import fixture from "../test/report.fixture.json";
import { App } from "./App";

function serve(body: unknown, ok = true) {
  vi.stubGlobal(
    "fetch",
    vi.fn(() => Promise.resolve({ ok, status: ok ? 200 : 404, json: () => Promise.resolve(body) })),
  );
}

afterEach(() => vi.unstubAllGlobals());

test("shows the design the gate chose and why the others are blocked", async () => {
  serve(fixture);
  render(<App />);
  expect(await screen.findByRole("heading", { name: /ships\.$/ })).toBeInTheDocument();
  const table = screen.getByRole("table");
  expect(within(table).getAllByText("Ships")).toHaveLength(1);
  expect(within(table).getAllByText(/not bit-identical/).length).toBeGreaterThan(0);
});

test("selecting a design shows its first differing prediction", async () => {
  serve(fixture);
  render(<App />);
  await screen.findByRole("table");
  await userEvent.click(screen.getByRole("button", { name: "Live, INT8 weights (per channel)" }));
  expect(screen.getByRole("figure", { name: /bits differ/ })).toBeInTheDocument();
});

test("switching to the attention model lists its designs", async () => {
  serve(fixture);
  render(<App />);
  await screen.findByRole("table");
  await userEvent.click(screen.getByRole("button", { name: "Attention" }));
  expect(screen.getByRole("button", { name: "Live, KV cache" })).toBeInTheDocument();
});

test("a missing report says how to produce it", async () => {
  serve({}, false);
  render(<App />);
  expect(await screen.findByRole("alert")).toHaveTextContent("rlp report");
});
