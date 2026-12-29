import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://cancerplebs.com",
  output: "static",
  build: {
    format: "directory",
  },
});
