import { SELF } from "cloudflare:test";
import { expect, it } from "vite-plus/test";

it("serves /v1/health and enforces auth/schema validation", async () => {
	const health = await SELF.fetch("https://boxon.dumawtf.com/v1/health");
	expect(health.status).toBe(200);
	const body = await health.json<{ ok: boolean; schema_version: number }>();
	expect(body.ok).toBe(true);
	expect(body.schema_version).toBe(1);

	const unauth = await SELF.fetch("https://boxon.dumawtf.com/admin/reports");
	expect(unauth.status).toBe(401);

	const bad = await SELF.fetch("https://boxon.dumawtf.com/v1/reports", {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ schema_version: 99 }),
	});
	expect(bad.status).toBe(400);
});
