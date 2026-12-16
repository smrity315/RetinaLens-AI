import React from 'react';
import { ShieldAlert } from 'lucide-react';

export default function DisclaimerBanner() {
  return (
    <div className="disclaimer-card">
      <ShieldAlert className="disclaimer-icon" size={22} />
      <div>
        <h4 className="disclaimer-title">Research & Educational Use Only</h4>
        <p className="disclaimer-body">
          This AI result is for research and educational purposes only and is not a clinical diagnosis. 
          Please consult a qualified eye-care professional for medical evaluation.
        </p>
      </div>
    </div>
  );
}
