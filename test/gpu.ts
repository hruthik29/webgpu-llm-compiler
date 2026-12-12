import { create, globals } from "webgpu";

Object.assign(globalThis, globals);

/** A real GPU when there is one, or Mesa's software one on a CI machine. */
export async function openGpu(powerPreference: GPUPowerPreference = "high-performance"): Promise<GPUDevice> {
  const gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference });
  if (!adapter) throw new Error("no GPU found");
  const { maxStorageBufferBindingSize, maxBufferSize, maxStorageBuffersPerShaderStage } = adapter.limits;
  const device = await adapter.requestDevice({
    requiredFeatures: adapter.features.has("timestamp-query") ? ["timestamp-query"] : [],
    requiredLimits: { maxStorageBufferBindingSize, maxBufferSize, maxStorageBuffersPerShaderStage },
  });
  device.addEventListener("uncapturederror", (e) => {
    throw new Error(e.error.message);
  });
  keep.push(gpu, device);
  return device;
}
/** The device stops working if these are cleaned up. */
const keep: unknown[] = [];
