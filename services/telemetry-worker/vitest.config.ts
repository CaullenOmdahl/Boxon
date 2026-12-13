import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vite-plus";

process.env.ADMIN_TOKEN ??= "boxon-unit-test-token";
process.env.RATE_SALT ??= "boxon-unit-test-salt";

export default defineConfig({
	plugins: [cloudflareTest({ config: true })],
});
