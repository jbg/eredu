inline float ordered_softcapped_product_f32(float gate, float up, float4 caps) {
    float capped_gate = ordered_tanh_f32(gate * caps.z) * caps.x;
    float capped_up = ordered_tanh_f32(up * caps.w) * caps.y;
    return (capped_gate * ordered_sigmoid_f32(gate)) * capped_up;
}
