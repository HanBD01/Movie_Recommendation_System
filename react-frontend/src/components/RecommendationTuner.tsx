import type { TunerValues } from "../types/movie";
import { Icon } from "./Icon";
import { RangeControl } from "./RangeControl";

type RecommendationTunerProps = {
  values: TunerValues;
  onChange: (values: TunerValues) => void;
  onReset: () => void;
};

export function RecommendationTuner({
  values,
  onChange,
  onReset,
}: RecommendationTunerProps) {
  return (
    <section className="tuner" aria-labelledby="tuner-title">
      <div className="tuner-heading">
        <div>
          <span className="section-icon">
            <Icon name="sliders" size={18} />
          </span>
          <div>
            <h2 id="tuner-title">Tune your recommendations</h2>
            <p>Adjust the balance and watch your picks change.</p>
          </div>
        </div>
        <button className="reset-button" onClick={onReset} type="button">
          Reset
        </button>
      </div>

      <div className="control-grid">
        <RangeControl
          label="Relevance"
          description="Match my taste"
          value={values.relevance}
          onChange={(relevance) => onChange({ ...values, relevance })}
        />
        <RangeControl
          label="Novelty"
          description="Show me hidden gems"
          value={values.novelty}
          onChange={(novelty) => onChange({ ...values, novelty })}
        />
        <RangeControl
          label="Variety"
          description="Mix up genres and eras"
          value={values.variety}
          onChange={(variety) => onChange({ ...values, variety })}
        />
      </div>
    </section>
  );
}
