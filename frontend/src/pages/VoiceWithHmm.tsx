import VoicePage from './Voice'
import { GmmHmmVoicePanel } from '../components/GmmHmmVoice'

/** /voice route: the protected OMNI voice page (pages/Voice.tsx, unchanged) + the MFCC + GMM-HMM panel. */
export default function VoiceWithHmmPage() {
  return (
    <div className="flex flex-col gap-4">
      <VoicePage />
      <div className="min-w-[1100px] px-4 pb-4"><GmmHmmVoicePanel /></div>
    </div>
  )
}
