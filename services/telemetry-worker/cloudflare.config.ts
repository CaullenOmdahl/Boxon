import { bindings, defineConfig } from "cf/config";
import * as entrypoint from "./src/index.ts" with { type: "cf-worker" };

export default defineConfig({
	worker: {
		name: "boxon-telemetry",
		compatibilityDate: "2026-11-17",
		entrypoint,
		domains: ["boxon.dumawtf.com"],
		env: {
			DB: bindings.d1({
				id: "d521f00f-b61d-404f-9ced-cfcd99460ea6",
				name: "boxon-telemetry",
			}),
			REPORTS_BUCKET: bindings.r2({
				name: "boxon-telemetry",
			}),
			ADMIN_TOKEN: bindings.secret(),
			RATE_SALT: bindings.secret(),
		},
	},
});
