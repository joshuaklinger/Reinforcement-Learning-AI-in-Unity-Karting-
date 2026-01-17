using UnityEngine;

namespace KartGame.KartSystems {

    public class KeyboardInput : BaseInput
    {
        public string TurnInputName = "Horizontal";
        public string AccelerateButtonName = "Accelerate";
        public string BrakeButtonName = "Brake";

        public override InputData GenerateInput() {
          return new InputData
          {
            Accelerate = (Input.GetButton(AccelerateButtonName) ? 1f : 0f),
            Brake = (Input.GetButton(BrakeButtonName) ? 1f : 0f),
            TurnInput = Input.GetAxis("Horizontal")
          };
        }
    }
}
